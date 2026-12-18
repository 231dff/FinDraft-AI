"""判断层温度缩放离线标定工具 (Temperature Calibration for BGE-M3 Prototype Judgment)

对应面试追问 Q2：
- 双塔 Cosine 相似度本身不是校准过的后验概率；
- 通过带真实意图标签的离线验证集，网格搜索最优温度参数 T*，
  最小化 NLL（Negative Log-Likelihood）与 ECE（Expected Calibration Error），
  并联合验证在双门控 (threshold=0.60, min_sim=0.42, min_margin=0.04) 下的精度/拒识率权衡。

零外部 API Token 消耗，完全基于本地共享 models/bge-m3 运行。

用法:
    python -m evals.calibrate_judgment
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.react import _INTENT_PROTOTYPES
from config import PROJECT_ROOT
from utils.calibration import compute_brier_score, compute_ece
from utils.embeddings import encode_texts
from utils.judgment import _dot, _get_candidate_vectors, _softmax_probs

DEFAULT_REPORT_DIR = PROJECT_ROOT / "evals" / "reports"

# 分层验证集（5 个真实意图 × 10 题 = 50 题，覆盖清晰问法、口语表达及跨意图边界干扰项）
CALIBRATION_VALIDATION_SET: list[dict[str, str]] = [
    # 1. equity_snapshot (10)
    {"id": "cal_01", "intent": "equity_snapshot", "query": "分析宁德时代2024年营业收入和综合毛利率表现"},
    {"id": "cal_02", "intent": "equity_snapshot", "query": "查一下比亚迪最新一季度的净利润与现金流状况"},
    {"id": "cal_03", "intent": "equity_snapshot", "query": "看看贵州茅台近期业绩快照和核心财务指标"},
    {"id": "cal_04", "intent": "equity_snapshot", "query": "帮我梳理招商银行2024年净息差与资产质量表现"},
    {"id": "cal_05", "intent": "equity_snapshot", "query": "中芯国际今年研发费用率及资本开支怎么变动"},
    {"id": "cal_06", "intent": "equity_snapshot", "query": "工商银行三季报营业收入、ROE和分红率怎么样"},
    {"id": "cal_07", "intent": "equity_snapshot", "query": "腾讯控股云业务收入增速及毛利率改善情况"},
    {"id": "cal_08", "intent": "equity_snapshot", "query": "海康威视去年应收账款周转天数与经营现金流净额"},
    {"id": "cal_09", "intent": "equity_snapshot", "query": "帮我看看格力电器最新财报里的有息负债和货币资金"},
    {"id": "cal_10", "intent": "equity_snapshot", "query": "迈瑞医疗海外营收占比和净利率今年有什么变化"},
    # 2. risk_scan (10)
    {"id": "cal_11", "intent": "risk_scan", "query": "排查万科A近期有哪些到期债务违约隐患和暴雷信号"},
    {"id": "cal_12", "intent": "risk_scan", "query": "扫描某新能源车企最近是否收到监管问询函及诉讼异常"},
    {"id": "cal_13", "intent": "risk_scan", "query": "查一下这家科技公司存货减值计提与商誉暴雷风险"},
    {"id": "cal_14", "intent": "risk_scan", "query": "看看最近有没有公司高管异常减持或审计师保留意见预警"},
    {"id": "cal_15", "intent": "risk_scan", "query": "排查这家城投平台非标逾期及担保链传染风险"},
    {"id": "cal_16", "intent": "risk_scan", "query": "分析这家上市公司大股东高比例质押平仓风险"},
    {"id": "cal_17", "intent": "risk_scan", "query": "近期芯片板块某企业被传裁员和业绩大幅预亏的经营隐患"},
    {"id": "cal_18", "intent": "risk_scan", "query": "检测这家零售公司现金流恶化与供应商诉讼风险"},
    {"id": "cal_19", "intent": "risk_scan", "query": "这家医药企业核心产品集采降价冲击下的经营风险提示"},
    {"id": "cal_20", "intent": "risk_scan", "query": "帮我核查一下该公司是否存在关联交易占款异常风险"},
    # 3. comparison (10)
    {"id": "cal_21", "intent": "comparison", "query": "对比宁德时代和比亚迪2024年毛利率与研发费用率差异"},
    {"id": "cal_22", "intent": "comparison", "query": "贵州茅台与五粮液的预收款及净利率谁更高"},
    {"id": "cal_23", "intent": "comparison", "query": "招商银行和宁波银行在不良贷款率与拨备覆盖率上有什么区别"},
    {"id": "cal_24", "intent": "comparison", "query": "横向比较阿里巴巴与拼多多近三个季度的营收增速"},
    {"id": "cal_25", "intent": "comparison", "query": "中芯国际 vs 华虹半导体的产能利用率口径和毛利率差异"},
    {"id": "cal_26", "intent": "comparison", "query": "中国平安与中国人寿的新业务价值增速哪家表现更好"},
    {"id": "cal_27", "intent": "comparison", "query": "海尔智家和美的集团海外收入占比及汇率敏感度相比如何"},
    {"id": "cal_28", "intent": "comparison", "query": "迈瑞医疗与联影医疗在研发投入强度上相差多少"},
    {"id": "cal_29", "intent": "comparison", "query": "对比一下腾讯和网易的游戏业务毛利率谁更有优势"},
    {"id": "cal_30", "intent": "comparison", "query": "长江电力与华能国际的资产负债率和分红稳定度区别在哪"},
    # 4. compliance (10)
    {"id": "cal_31", "intent": "compliance", "query": "私募基金路演材料写预期年化保本保收益8%是否触发合规问题"},
    {"id": "cal_32", "intent": "compliance", "query": "核查跨境理财通单一投资者300万元额度规定及宣传口径"},
    {"id": "cal_33", "intent": "compliance", "query": "员工在财报窗口期前向亲属透露未公开并购信息涉及什么监管条例"},
    {"id": "cal_34", "intent": "compliance", "query": "核查代销公募基金宣传单中使用历史冠军业绩做标题是否违规"},
    {"id": "cal_35", "intent": "compliance", "query": "向非合格投资者推介高风险私募股权产品违反了哪项适当性规定"},
    {"id": "cal_36", "intent": "compliance", "query": "券商研报未披露分析师利益冲突声明可能涉及哪些监管条款"},
    {"id": "cal_37", "intent": "compliance", "query": "银行理财子公司产品说明书里承诺零回撤表述是否踩监管红线"},
    {"id": "cal_38", "intent": "compliance", "query": "上市公司重大合同延误披露可能触及交易所信息披露哪条规则"},
    {"id": "cal_39", "intent": "compliance", "query": "核查投顾机构在短视频平台直接推荐具体股票代码买点的合规风险"},
    {"id": "cal_40", "intent": "compliance", "query": "资管产品穿透核查底层非标资产比例超限涉及哪些监管细则"},
    # 5. general (10)
    {"id": "cal_41", "intent": "general", "query": "请解释什么是市盈率TTM和市净率PB的计算公式"},
    {"id": "cal_42", "intent": "general", "query": "今天北京时间几点开盘以及当前系统日期是什么时候"},
    {"id": "cal_43", "intent": "general", "query": "帮我计算一下如果年化收益率是7.5%，复利10年本金翻几倍"},
    {"id": "cal_44", "intent": "general", "query": "Python 的 asyncio.gather 和 asyncio.wait 有什么核心区别"},
    {"id": "cal_45", "intent": "general", "query": "查一下今天国内外宏观财经早报有哪些主要新闻"},
    {"id": "cal_46", "intent": "general", "query": "帮我算下 (1250 - 890) / 890 等于百分之多少"},
    {"id": "cal_47", "intent": "general", "query": "什么是 Prefix Cache（前缀缓存），在大模型推理里怎么省成本"},
    {"id": "cal_48", "intent": "general", "query": "美联储加息和降息周期一般是如何传导影响美债收益率的"},
    {"id": "cal_49", "intent": "general", "query": "SQL 里 B-Tree 索引和 pgvector HNSW 索引在检索原理上有何不同"},
    {"id": "cal_50", "intent": "general", "query": "帮我把 150000 美元按 7.22 汇率折算成人民币是多少万元"},
]


def evaluate_at_temperature(
    raw_sim_rows: list[dict[str, float]],
    gold_labels: list[str],
    temperature: float,
    *,
    threshold: float = 0.60,
    min_sim: float = 0.42,
    min_margin: float = 0.04,
) -> dict[str, Any]:
    """在指定温度 T 下计算 NLL、ECE、Brier Score 及三道门控指标。"""
    n = len(raw_sim_rows)
    if n == 0 or n != len(gold_labels):
        raise ValueError("raw_sim_rows and gold_labels must be non-empty and equal length")

    nll_sum = 0.0
    multi_brier_sum = 0.0
    top_probs: list[float] = []
    top_correct: list[int] = []
    accepted_correct = 0
    accepted_total = 0

    for sims, gold in zip(raw_sim_rows, gold_labels):
        probs = _softmax_probs(sims, temperature=temperature)
        ranked_sims = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_sim = ranked_sims[0]
        second_sim = ranked_sims[1][1] if len(ranked_sims) > 1 else -1.0
        margin = top_sim - second_sim
        top_p = float(probs.get(top_label, 0.0))

        gold_p = max(float(probs.get(gold, 0.0)), 1e-12)
        nll_sum += -math.log(gold_p)
        multi_brier_sum += sum(
            (float(p) - (1.0 if lbl == gold else 0.0)) ** 2 for lbl, p in probs.items()
        )

        is_hit = 1 if top_label == gold else 0
        top_probs.append(top_p)
        top_correct.append(is_hit)

        gate_pass = (top_sim >= min_sim) and (top_p >= threshold) and (margin >= min_margin)
        if gate_pass:
            accepted_total += 1
            accepted_correct += is_hit

    return {
        "temperature": round(temperature, 4),
        "samples": n,
        "nll": round(nll_sum / n, 4),
        "ece": compute_ece(top_probs, top_correct, n_bins=5),
        "top1_brier": compute_brier_score(top_probs, top_correct),
        "multiclass_brier": round(multi_brier_sum / n, 4),
        "top1_accuracy": round(sum(top_correct) / n, 4),
        "mean_top_confidence": round(sum(top_probs) / n, 4),
        "gated_accept_rate": round(accepted_total / n, 4),
        "gated_precision": round(accepted_correct / accepted_total, 4) if accepted_total else None,
        "abstain_rate": round((n - accepted_total) / n, 4),
    }


def optimize_temperature(
    raw_sim_rows: list[dict[str, float]],
    gold_labels: list[str],
    *,
    t_min: float = 0.01,
    t_max: float = 0.60,
    steps: int = 120,
    baseline_t: float = 0.08,
    threshold: float = 0.60,
    min_sim: float = 0.42,
    min_margin: float = 0.04,
) -> dict[str, Any]:
    """网格搜索最优温度参数 T_nll*（最小化 NLL）与 T_ece*（最小化 ECE）。"""
    baseline = evaluate_at_temperature(
        raw_sim_rows,
        gold_labels,
        baseline_t,
        threshold=threshold,
        min_sim=min_sim,
        min_margin=min_margin,
    )

    step_size = (t_max - t_min) / max(1, steps - 1)
    sweep = [
        evaluate_at_temperature(
            raw_sim_rows,
            gold_labels,
            t_min + i * step_size,
            threshold=threshold,
            min_sim=min_sim,
            min_margin=min_margin,
        )
        for i in range(steps)
    ]

    best_nll = min(sweep, key=lambda r: (r["nll"], r["ece"]))
    best_ece = min(sweep, key=lambda r: (r["ece"], r["nll"]))

    return {
        "baseline": baseline,
        "best_nll": best_nll,
        "best_ece": best_ece,
        "sweep_summary": sweep[:: max(1, len(sweep) // 12)],
    }


def run_calibration(output_dir: Path = DEFAULT_REPORT_DIR) -> dict[str, Any]:
    """使用本地 BGE-M3 原型相似度运行离线温度缩放标定并输出报告。"""
    proto_vecs = _get_candidate_vectors(_INTENT_PROTOTYPES)
    if proto_vecs is None:
        raise RuntimeError("BGE-M3 向量编码器不可用，无法执行本地判断层标定")

    queries = [row["query"] for row in CALIBRATION_VALIDATION_SET]
    gold_labels = [row["intent"] for row in CALIBRATION_VALIDATION_SET]
    q_vecs = encode_texts(queries, normalize=True)
    if len(q_vecs) != len(queries):
        raise RuntimeError("encode_texts 返回向量数量与样本数不一致")

    raw_sim_rows: list[dict[str, float]] = []
    misclassified: list[dict[str, Any]] = []
    for row, qv in zip(CALIBRATION_VALIDATION_SET, q_vecs):
        sims = {
            label: max((_dot(qv, pv) for pv in pvecs), default=-1.0)
            for label, pvecs in proto_vecs.items()
        }
        raw_sim_rows.append(sims)
        top_label = max(sims.items(), key=lambda kv: kv[1])[0]
        if top_label != row["intent"]:
            misclassified.append({
                "id": row["id"],
                "gold": row["intent"],
                "pred": top_label,
                "query": row["query"],
                "scores": {k: round(v, 4) for k, v in sims.items()},
            })

    opt = optimize_temperature(raw_sim_rows, gold_labels)
    best_nll = opt["best_nll"]
    baseline = opt["baseline"]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(CALIBRATION_VALIDATION_SET),
        "intents": sorted(_INTENT_PROTOTYPES.keys()),
        "baseline_temperature": baseline["temperature"],
        "recommended_temperature_nll": best_nll["temperature"],
        "recommended_temperature_ece": opt["best_ece"]["temperature"],
        "baseline": baseline,
        "best_nll": best_nll,
        "best_ece": opt["best_ece"],
        "nll_delta": round(best_nll["nll"] - baseline["nll"], 4),
        "ece_delta": round(best_nll["ece"] - baseline["ece"], 4),
        "misclassified_top1": misclassified,
        "sweep_summary": opt["sweep_summary"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "judgment_calibration_report.json"
    md_path = output_dir / "judgment_calibration_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# 判断层 BGE-M3 温度缩放离线标定报告",
        "",
        f"- 生成时间: `{report['generated_at']}`",
        f"- 验证集规模: `{report['dataset_size']}` 题（5 个意图 × 10 题，本地 BGE-M3 0 Token 消耗）",
        f"- 当前线上默认温度: `T = {baseline['temperature']}`",
        f"- 最小化 NLL 最优温度: `T_nll* = {best_nll['temperature']}`（NLL 变化 `{report['nll_delta']:+.4f}`）",
        f"- 最小化 ECE 最优温度: `T_ece* = {opt['best_ece']['temperature']}`",
        "",
        "## 核心指标对比",
        "",
        "| 方案 | Temperature `T` | NLL ↓ | ECE ↓ | Top-1 Brier ↓ | Top-1 Acc ↑ | 平均置信度 | 门控通过率 | 门控精度 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in [
        ("默认基线", baseline),
        ("NLL 最优 `T_nll*`", best_nll),
        ("ECE 最优 `T_ece*`", opt["best_ece"]),
    ]:
        prec = f"{item['gated_precision']:.2%}" if item["gated_precision"] is not None else "N/A"
        md_lines.append(
            f"| {name} | {item['temperature']} | {item['nll']} | {item['ece']} | "
            f"{item['top1_brier']} | {item['top1_accuracy']:.2%} | {item['mean_top_confidence']:.2%} | "
            f"{item['gated_accept_rate']:.2%} | {prec} |"
        )

    md_lines.extend(["", "## 温度扫描轨迹（采样点）", "", "| T | NLL | ECE | 平均置信度 | 门控通过率 | 门控精度 |", "|---:|---:|---:|---:|---:|---:|"])
    for pt in opt["sweep_summary"]:
        prec = f"{pt['gated_precision']:.2%}" if pt["gated_precision"] is not None else "N/A"
        md_lines.append(
            f"| {pt['temperature']} | {pt['nll']} | {pt['ece']} | {pt['mean_top_confidence']:.2%} | {pt['gated_accept_rate']:.2%} | {prec} |"
        )

    if misclassified:
        md_lines.extend(["", "## Top-1 误判样本分析（供扩充原型或替换 Cross-Encoder 参考）", "", "| ID | 真实意图 | BGE-M3 Top1 | 问题 |", "|---|---|---|---|"])
        for m in misclassified:
            md_lines.append(f"| {m['id']} | `{m['gold']}` | `{m['pred']}` | {m['query']} |")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Temperature Calibration for BGE-M3 Judgment Layer")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()
    report = run_calibration(output_dir=args.output_dir)
    print(json.dumps({
        "dataset_size": report["dataset_size"],
        "baseline": report["baseline"],
        "best_nll": report["best_nll"],
        "best_ece": report["best_ece"],
        "report_md": str(args.output_dir / "judgment_calibration_report.md"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
