from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alignment import align_pair, TransitionResult
from .config import Config, EstimatorParams
from .encoder import Encoder, cosine
from .estimator import rescore
from .io import read_jsonl
from .metrics import Ledger, kitagawa, pooled_alpha, severity_decomposition, severity_parts
from .pipeline import rs_from_dict
from .schema import ResponseScore, Transition
from .stats import (cluster_robust_proportion, dunn, friedman_w, holm, kruskal_eta, mixed_model,
                    pairwise_wilcoxon_holm, wilcoxon_rrb, wilson)

LABELS = [t.value for t in Transition]


def _tr_from_row(r: dict[str, Any]) -> TransitionResult:
    from .alignment import SourceFate
    return TransitionResult(cascade_id=r["cascade_id"], step=r["step"],
                            fates=[SourceFate(f["source"], Transition(f["label"]), f["target"], f["sim"], f["dq"]) for f in r["fates"]],
                            introduced_correct=r["introduced_correct"], introduced_halluc=r["introduced_halluc"],
                            introduced_unverifiable=r["introduced_unverifiable"],
                            n_source_verifiable=r["n_source_verifiable"], n_target_verifiable=r["n_target_verifiable"],
                            n_target_all=r["n_target_all"], matched_verifiable_targets=r["matched_verifiable_targets"])


def _find(d: Path, name: str) -> Path | None:
    for ext in (".jsonl", ".jsonl.gz"):
        if (d / f"{name}{ext}").exists():
            return d / f"{name}{ext}"
    return None


@dataclass
class Store:
    out: Path
    responses: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    transitions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def scores(self, name: str) -> list[dict[str, Any]]:
        if name not in self.responses:
            p = _find(self.out / "scores", name)
            self.responses[name] = list(read_jsonl(p)) if p else []
        return self.responses[name]

    def trans(self, name: str) -> list[dict[str, Any]]:
        if name not in self.transitions:
            p = _find(self.out / "transitions", name)
            self.transitions[name] = list(read_jsonl(p)) if p else []
        return self.transitions[name]

    def frame(self, name: str) -> pd.DataFrame:
        rows = []
        for r in self.scores(name):
            rs = rs_from_dict(r)
            rows.append({k: r.get(k) for k in ("run_set", "cascade_id", "task_id", "domain", "depth", "stage",
                                               "model_key", "latency_s", "input_tokens", "output_tokens", "method",
                                               "returned_model")}
                        | {"order": "-".join(r.get("order") or []), "H": rs.H, "accuracy": rs.accuracy,
                           "coverage": rs.coverage, "a": rs.a, "vacc": rs.verifiable_accuracy, "pi": rs.pi,
                           "risk": rs.risk, "quality": rs.quality, "drift": rs.drift, "n_claims": len(rs.claims),
                           "n_verifiable": len(rs.verifiable)})
        return pd.DataFrame(rows)

    def response_scores(self, name: str) -> dict[tuple[str, int], ResponseScore]:
        return {(r["cascade_id"], r["stage"]): rs_from_dict(r) for r in self.scores(name)}


def cascade_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in df.sort_values("stage").groupby("cascade_id"):
        g = g.set_index("stage")
        L = int(g.index.max())
        H1, HL = g.loc[1, "H"], g.loc[L, "H"]
        rows.append({"cascade_id": cid, "task_id": g["task_id"].iloc[0], "domain": g["domain"].iloc[0],
                     "depth": L, "order": g["order"].iloc[0], "H1": H1, "HL": HL,
                     "alpha": HL / H1 if H1 else np.nan, "Gamma_rel": (HL - H1) / H1 if H1 else np.nan,
                     "acc1": g.loc[1, "accuracy"], "accL": g.loc[L, "accuracy"],
                     "decay": g.loc[1, "accuracy"] - g.loc[L, "accuracy"],
                     "cov1": g.loc[1, "coverage"], "covL": g.loc[L, "coverage"], "a1": g.loc[1, "a"], "aL": g.loc[L, "a"],
                     "quality": g.loc[L, "quality"], "risk": g.loc[L, "risk"], "drift": g.loc[L, "drift"],
                     "latency": g["latency_s"].sum(),
                     "dH": float(np.nanmean(np.diff(g["H"].values))),
                     "dAcc": float(np.nanmean(np.diff(g["accuracy"].values))),
                     "dQ": float(np.nanmean(np.diff(g["quality"].values.astype(float))))})
    return pd.DataFrame(rows)


class Analysis:
    def __init__(self, cfg: Config, enc: Encoder | None = None):
        self.cfg, self.enc = cfg, enc
        self.st = Store(cfg.out_dir)
        self.R: dict[str, Any] = {}

    def overall(self) -> None:
        df = self.st.frame("core")
        self.R["overall"] = {k: float(df[k].mean()) for k in ("H", "accuracy", "coverage", "quality", "risk", "drift",
                                                              "latency_s", "output_tokens", "input_tokens", "n_claims")}
        self.R["overall"]["H_sd"] = float(df["H"].std())
        self.R["overall"]["n_responses"] = int(len(df))
        self.R["overall"]["no_verifiable"] = int(df["H"].isna().sum())
        st = df.groupby("stage").agg(responses=("H", "size"), H=("H", "mean"), accuracy=("accuracy", "mean"),
                                     coverage=("coverage", "mean"), a=("a", "mean"), quality=("quality", "mean"),
                                     output_tokens=("output_tokens", "mean"), claims=("n_claims", "mean"),
                                     latency=("latency_s", "mean"))
        self.R["stage_summary"] = st.reset_index()

    def chain(self) -> None:
        df = self.st.frame("core")
        cf = cascade_frame(df)
        rows = []
        for L, g in cf.groupby("depth"):
            rows.append({"depth": L, "H1": g.H1.mean(), "HL": g.HL.mean(), "alpha": pooled_alpha(g.H1, g.HL),
                         "Gamma_rel": g.Gamma_rel.mean(), "acc1": g.acc1.mean(), "accL": g.accL.mean(),
                         "decay": g.decay.mean(), "quality": g.quality.mean(), "risk": g.risk.mean(),
                         "drift": g.drift.mean(), "alpha_median": g.alpha.median(),
                         "share_below_1": float((g.alpha < 1).mean())})
        self.R["chain"] = pd.DataFrame(rows)
        self.R["cascades"] = cf
        d3 = df[df.depth == 3]
        s23 = d3.pivot_table(index="cascade_id", columns="stage", values="H")
        self.R["stage23_drop"] = float((s23[2] - s23[3]).mean())

    def decompositions(self) -> None:
        cf = self.R["cascades"]
        rows = []
        for L, g in cf.groupby("depth"):
            k = kitagawa(g.cov1.mean(), g.a1.mean(), g.covL.mean(), g.aL.mean())
            per = [kitagawa(r.cov1, r.a1, r.covL, r.aL) for r in g.itertuples()]
            rows.append({"depth": L, "cov1": g.cov1.mean(), "covL": g.covL.mean(), "a1": g.a1.mean(), "aL": g.aL.mean(),
                         "dAcc": g.accL.mean() - g.acc1.mean(), "cov_term": np.mean([p["coverage_term"] for p in per]),
                         "acc_term": np.mean([p["accuracy_term"] for p in per]),
                         "p_da": wilcoxon_rrb(g.aL - g.a1)["p"], "p_dcov": wilcoxon_rrb(g.covL - g.cov1)["p"],
                         "r_da": wilcoxon_rrb(g.aL - g.a1)["r_rb"], "r_dcov": wilcoxon_rrb(g.covL - g.cov1)["r_rb"],
                         "pooled": k})
        self.R["acc_decomp"] = pd.DataFrame(rows)
        rs = self.st.response_scores("core")
        df = self.st.frame("core")
        ids = df[df.depth == 3].cascade_id.unique()
        p0 = severity_parts([rs[(c, 1)] for c in ids])
        p1 = severity_parts([rs[(c, 3)] for c in ids])
        self.R["h_decomp"] = {"stage1": p0, "stage3": p1, **severity_decomposition(p0, p1)}

    def transitions(self) -> None:
        rows = [r for r in self.st.trans("core") if r["kind"] == "adjacent"]
        trs = [(r, _tr_from_row(r)) for r in rows]
        bal = [r["flow_balanced"] and r["partition_ok"] for r in rows]
        self.R["flow_balance_ok"] = float(np.mean(bal)) if bal else np.nan
        from .alignment import pooled_rates
        tab = {}
        for step in (1, 2):
            tab[f"A{step}->A{step + 1}"] = pooled_rates([t for r, t in trs if r["step"] == step])
        tab["pooled"] = pooled_rates([t for _, t in trs])
        self.R["transition_table"] = pd.DataFrame(tab)
        led = {k: Ledger.of([t for r, t in trs if (k == "pooled" or r["step"] == k)]).as_dict() for k in (1, 2, "pooled")}
        self.R["ledger"] = led
        ret = {s: float(np.mean([t.retention() for r, t in trs if r["step"] == s])) for s in (1, 2)}
        self.R["retention"] = ret
        q = {}
        for r, t in trs:
            q.setdefault(r["task_id"], []).append(t)
        nfb = np.array([Ledger.of(v).NFB for v in q.values()])
        self.R["nfb_test"] = wilcoxon_rrb(nfb[np.isfinite(nfb)])
        per_q = []
        for r, t in trs:
            c = t.counts()
            per_q.append({"task_id": r["task_id"], "domain": r["domain"], "step": r["step"], "n_source": t.n_source_verifiable,
                          "corrected": c[Transition.CORRECTED], "del_halluc": c[Transition.DELETED_HALLUC],
                          "kept": sum(c[x] for x in (Transition.WEAKENED, Transition.PRESERVED, Transition.AMPLIFIED)),
                          "overcorrected": c[Transition.OVERCORRECTED], "del_correct": c[Transition.DELETED_CORRECT]})
        pq = pd.DataFrame(per_q).groupby(["task_id", "domain", "step"], as_index=False).sum()
        self.R["per_question_transitions"] = pq.rename(columns={"step": "transition", "task_id": "question"})

    def tau_sensitivity(self, taus=(0.65, 0.70, 0.75, 0.80, 0.85)) -> None:
        if self.enc is None:
            return
        rs = self.st.response_scores("core")
        by_c: dict[str, list[int]] = {}
        for c, s in rs:
            by_c.setdefault(c, []).append(s)
        rows = []
        cache: dict[tuple[str, int], np.ndarray] = {}
        for tau_a in taus:
            p = self.cfg.estimator.with_(tau_a=tau_a, tau_m=min(self.cfg.estimator.tau_m, tau_a - 1e-6))
            res = []
            for c, stages in by_c.items():
                stages = sorted(stages)
                for a, b in zip(stages, stages[1:]):
                    for key in ((c, a), (c, b)):
                        if key not in cache:
                            cache[key] = self.enc.encode([x.text for x in rs[key].claims])
                    S = cosine(cache[(c, a)], cache[(c, b)])
                    res.append(align_pair(rs[(c, a)].claims, rs[(c, b)].claims, S, p))
            from .alignment import pooled_rates
            pr = pooled_rates(res)
            rows.append({"tau_a": tau_a, "corrected": pr["corrected"], "merged": pr["merged"],
                         "deleted_correct": pr["deleted_correct"], "introduced_halluc": pr["introduced_halluc"]})
        self.R["tau_a_sensitivity"] = pd.DataFrame(rows)

    def ablation(self) -> None:
        rs = self.st.response_scores("core")
        df = self.st.frame("core")
        ids = df[df.depth == 3].cascade_id.unique()
        base = self.cfg.estimator
        variants = {"Full CHP": (base, None, False), "Judge only (w=0)": (base, 0.0, False),
                    "Grounding only (w=1)": (base, 1.0, False), "Fixed weight w=0.5": (base, 0.5, False),
                    "No error penalty": (base.with_(lambda_x=0.0), None, False),
                    "Unverifiable claims counted": (base, None, True)}
        full = None
        rows = []
        for name, (p, w, count_all) in variants.items():
            H1, H3 = [], []
            for c in ids:
                for st, acc in ((1, H1), (3, H3)):
                    r = rescore(rs[(c, st)], p, w)
                    vals = [x.h for x in (r.claims if count_all else r.verifiable)]
                    acc.append(np.mean(vals) if vals else np.nan)
            H1, H3 = np.asarray(H1), np.asarray(H3)
            allv = np.r_[H1, H3]
            if full is None:
                full = allv
            from scipy.stats import spearmanr
            ok = np.isfinite(allv) & np.isfinite(full)
            rows.append({"variant": name, "H1": np.nanmean(H1), "H3": np.nanmean(H3), "alpha3": np.nanmean(H3) / np.nanmean(H1),
                         "spearman": float(spearmanr(allv[ok], full[ok]).statistic)})
        self.R["ablation"] = pd.DataFrame(rows)

    def sensitivity(self) -> None:
        rs = self.st.response_scores("core")
        df = self.st.frame("core")
        ids = df[df.depth == 3].cascade_id.unique()
        b = self.cfg.estimator

        def alpha(p: EstimatorParams) -> float:
            h1 = [rescore(rs[(c, 1)], p).H for c in ids]
            h3 = [rescore(rs[(c, 3)], p).H for c in ids]
            return pooled_alpha([x for x in h1], [x for x in h3])

        grid = {"tau": [b.tau - 0.05, b.tau + 0.05], "tau_x": [b.tau_x - 0.05, b.tau_x + 0.05],
                "gamma": [b.gamma * 0.5, b.gamma * 2], "w_max": [0.3, 0.5]}
        self.R["sensitivity"] = {k: [alpha(b.with_(**{k: v})) for v in vs] for k, vs in grid.items()}

    def homogeneous(self) -> None:
        df = self.st.frame("homogeneous")
        if df.empty:
            return
        cf = cascade_frame(df)
        cf["model"] = cf["order"].str.split("-").str[0]
        rows, tests = [], []
        for m, g in cf.groupby("model"):
            for L, h in g.groupby("depth"):
                rows.append({"model": m, "depth": L, "HL": h.HL.mean(), "alpha": pooled_alpha(h.H1, h.HL),
                             "acc": h.accL.mean(), "quality": h.quality.mean(), "drift": h.drift.mean(), "risk": h.risk.mean()})
            pv = g.pivot_table(index="task_id", columns="depth", values="HL")
            tests.append({"model": m, **wilcoxon_rrb(pv[3], pv[2])})
        t = pd.DataFrame(tests)
        t["p_holm"] = holm(t["p"].values)
        self.R["homogeneous"] = pd.DataFrame(rows)
        self.R["homogeneous_tests"] = t

    def model_order(self) -> None:
        df = self.st.frame("order")
        if df.empty:
            return
        cf = cascade_frame(df)
        tab = cf.groupby("order").agg(H3=("HL", "mean"), acc=("accL", "mean"), quality=("quality", "mean"),
                                      drift=("drift", "mean"), risk=("risk", "mean"), time=("latency", "mean")).reset_index()
        self.R["model_order"] = tab.sort_values("H3")
        out = {}
        for metric in ("HL", "accL", "latency"):
            pv = cf.pivot_table(index="task_id", columns="order", values=metric)
            out[metric] = {"friedman": friedman_w(pv.values), "pairs": pairwise_wilcoxon_holm(pv.values, list(pv.columns))}
        self.R["model_order_tests"] = out

    def domains(self) -> None:
        df = self.st.frame("core")
        tab = df.groupby("domain").agg(H=("H", "mean"), acc=("accuracy", "mean"), vacc=("vacc", "mean"),
                                       cov=("coverage", "mean"), quality=("quality", "mean"), risk=("risk", "mean"),
                                       drift=("drift", "mean")).sort_values("H", ascending=False).reset_index()
        self.R["domains"] = tab
        qm = df.groupby(["domain", "task_id"])["H"].mean().reset_index()
        groups = [g["H"].values for _, g in qm.groupby("domain")]
        names = [d for d, _ in qm.groupby("domain")]
        self.R["domain_test"] = {"kw": kruskal_eta(groups), "dunn": dunn(groups, names)}

    def baselines(self) -> None:
        df = self.st.frame("baselines")
        if df.empty:
            return
        tab = df.groupby("method").agg(H=("H", "mean"), acc=("accuracy", "mean"), quality=("quality", "mean")).reset_index()
        core = self.R["chain"].set_index("depth")
        tab = pd.concat([tab, pd.DataFrame([{"method": "3-agent cascade", "H": core.loc[3, "HL"], "acc": core.loc[3, "accL"],
                                             "quality": core.loc[3, "quality"]}])], ignore_index=True)
        self.R["baselines"] = tab

    def injection(self) -> None:
        rows = [r for r in self.st.trans("injection") if r["kind"] == "planted" and "label" in r]
        if not rows:
            return
        df = pd.DataFrame(rows)
        fate = {}
        for st, g in df.groupby("after_stage"):
            c = g["label"].value_counts(normalize=True) * 100
            fate[f"A{st}"] = {"corrected": c.get("corrected", 0.0), "deleted": c.get("deleted", 0.0),
                              "kept_weakened": c.get("weakened", 0.0),
                              "kept_preserved_amplified": c.get("preserved", 0.0) + c.get("amplified", 0.0),
                              "merged": c.get("merged", 0.0), "unverifiable": c.get("unverifiable", 0.0)}
        last = df[df.after_stage == df.after_stage.max()]
        n, k = len(last), int(last.survived.sum())
        surv = {"k": k, "n": n, "rate": k / n, "wilson": wilson(k, n),
                "cluster": cluster_robust_proportion(last.survived.astype(float), last.task_id)}
        forms = {f: {"k": int(g.survived.sum()), "n": len(g), "wilson": wilson(int(g.survived.sum()), len(g))}
                 for f, g in last.groupby("form")}
        a2 = df[df.after_stage == 2]
        surv2 = a2[a2.survived]
        snow = float(surv2.snowball.mean()) if len(surv2) else np.nan
        reint = int(last.reintroduced.sum())
        both = int((last.set_index("cascade_id").survived & a2.set_index("cascade_id").survived.reindex(last.cascade_id).values).sum())
        sev = {f"A{st}": {"corrected": g[g.label == "corrected"].severity.dropna().tolist(),
                          "kept": g[g.survived].severity.dropna().tolist()} for st, g in df.groupby("after_stage")}
        sev["o1"] = df.drop_duplicates("cascade_id").planted_severity.tolist()
        self.R["injection"] = {"fate": fate, "survival": surv, "forms": forms, "snowball_given_survival": snow,
                               "reintroduced": reint, "survived_both": both, "detected_at_o1": float(df.drop_duplicates("cascade_id").planted_detected.mean()),
                               "severity": sev}

    def stats(self) -> None:
        cf = self.R["cascades"]
        out = []
        q = cf.groupby("task_id")[["dH", "dAcc", "dQ"]].mean()
        for m, lab in (("dH", "Hallucination"), ("dAcc", "Factual accuracy"), ("dQ", "Response quality")):
            out.append({"comparison": "Stage i->i+1 (question)", "metric": lab, **wilcoxon_rrb(q[m])})
        d3 = self.st.frame("core")
        d3 = d3[d3.depth == 3].pivot_table(index="cascade_id", columns="stage", values="H")
        out.append({"comparison": "Stage 2->3 (cascade)", "metric": "Hallucination", **wilcoxon_rrb(d3[3], d3[2])})
        for m, lab in (("HL", "Final hallucination"), ("alpha", "Amplification factor"), ("decay", "Factual decay"),
                       ("drift", "Final-stage drift"), ("risk", "Final cascade risk")):
            pv = cf.pivot_table(index="task_id", columns="depth", values=m)
            out.append({"comparison": "Depth 2 vs 3 (question)", "metric": lab, **wilcoxon_rrb(pv[3], pv[2])})
        c3 = cf[cf.depth == 3]
        out.append({"comparison": "Stage 1->3 (cascade)", "metric": "Coverage", **wilcoxon_rrb(c3.covL, c3.cov1)})
        out.append({"comparison": "Stage 1->3 (cascade)", "metric": "Verifiable accuracy a", **wilcoxon_rrb(c3.aL, c3.a1)})
        out.append({"comparison": "Transitions (question)", "metric": "Net factual balance", **self.R["nfb_test"]})
        df = pd.DataFrame(out)
        fam = df["comparison"].str.extract(r"^(Stage i|Stage 2|Depth|Stage 1|Trans)")[0]
        df["p_holm"] = np.nan
        for f, idx in df.groupby(fam).groups.items():
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].values)
        self.R["tests"] = df

    def mixed(self) -> None:
        df = self.st.frame("core").dropna(subset=["H"]).copy()
        df["question"] = df["task_id"]
        df["cascade"] = df["cascade_id"]
        df["z_claims"] = (df.n_claims - df.n_claims.mean()) / df.n_claims.std()
        df["z_len"] = (df.output_tokens - df.output_tokens.mean()) / df.output_tokens.std()
        try:
            self.R["mixed_adjusted"] = mixed_model(df, "H ~ stage + C(domain) + z_claims + z_len")
            self.R["mixed_total"] = mixed_model(df, "H ~ stage + C(domain)")
        except Exception as e:
            self.R["mixed_error"] = str(e)

    def run(self) -> dict[str, Any]:
        for step in (self.overall, self.chain, self.decompositions, self.transitions, self.tau_sensitivity,
                     self.ablation, self.sensitivity, self.homogeneous, self.model_order, self.domains,
                     self.baselines, self.injection, self.stats, self.mixed):
            step()
        return self.R
