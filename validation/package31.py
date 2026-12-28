"""Build the external review from a whitelist. No live requests or private configuration."""
import csv
from dataclasses import asdict
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from validation.study31 import CFG,DAY,OUT

LEGACY=Path("outputs/etf-v3-feedback/ETF_V3_REVIEW.zip")
ARCHIVE=OUT/"ETF_V31_REVIEW.zip"
BOOK=OUT/"ETF_SCORE_VALIDATION_V31.xlsx"
SUPP="validation/supplement-"+DAY+".json"
SCORES=(OUT/"ETF_SCORE_COMPARISON_V31.csv").as_posix()
COMPONENTS=(OUT/"ETF_COMPONENT_COMPARISON_V31.csv").as_posix()
REVIEWS=Path("docs/reviews")
DOCS=[REVIEWS/"V31_ANALYTICS_REVIEW.md",REVIEWS/"V31_AUDIT_RESOLUTION.md",
      Path("docs/ETF_SCORE_EXPLANATION.md"),Path("docs/V4_RESEARCH_PROPOSAL.md")]
BRIEF=OUT/"ETF_V31_BRIEF.md"
PROMPT="""# Independent review of experimental ETF scoring v3.1

Evaluate this model as a quantitative reviewer. Keep the five formulas and the role of missing evidence separate. Recalculate the main claims. Identify new failure cases and name the strongest counterexample to each conclusion about differentiation, coverage or reliability. Separate confirmed mathematical errors from modeling preferences and source limitations.

1. Verify the 188-score legacy baseline and the 0.992857 matched-horizon comparison. Rebuild v3.1 for at least one quarantined fund and one fund with verified flows. Check the observed composite, each contribution and the maximum attainable coverage.
2. Challenge the daily flow checks, fiscal pairing, duplicate handling, transaction evidence, source cutoffs and calendar assumptions. Specify the smallest failing fixture and the direction of the error.
3. Distinguish the effect of new evidence from changed calculations. Inspect reference support and sampling, missing foreign issuers, shorter histories and common exposures. Assess whether gains survive matched samples and deletion tests.
4. Report findings in order of severity with formula, file or table, numerical impact, remedy, test and remaining uncertainty. State what you actually ran. Do not infer predictive validity from same-date correlations. Keep the model independent of investor preferences and avoid investment advice.

"""
GUIDE=PROMPT+"""## Offline procedure

Use a clean extraction and a Python environment with the dependencies in requirements.txt. The tested interpreter was Python 3.14. The numerical verifier itself needs only NumPy, pandas and exchange_calendars in addition to the standard library. No credentials, provider access, local notebooks or personal environment variables are required. Interpreter and dependency binaries are external prerequisites.

Check the published outputs before regenerating them. From the extraction root run

~~~text
python -m validation.verify_etf_v3 outputs/etf-v3-feedback/ETF_V3_REVIEW.zip
python -m validation.verify_etf_v31
python -W ignore::DeprecationWarning -m validation.regress31
python -m validation.study31
python -m validation.verify_etf_v31
~~~

The regression runner uses unittest discovery with the tests directory and refreshes validation/regression31.json on success. The study rebuilds the two V31 CSVs and outputs/etf-v31/ETF_SCORE_VALIDATION_V31.xlsx. Workbook archive timestamps and chart metadata can change between builds. Compare numerical contents. Default selection remains Measured v1. Set ETF_SCORE_VERSION=v3.1 to choose the experimental headline in the application.

Read V31_ANALYTICS_REVIEW.md, V31_AUDIT_RESOLUTION.md and ETF_SCORE_EXPLANATION.md. The single-file ETF_V31_BRIEF.md combines the key tables and review material. The original audit and verifier are included alongside the intact sanitized original archive. The new verifier does not import scoring or validation modules. It checks all exported composites and computes v3.1 directly from evidence. Older raw logic is additionally covered by the original verifier and application replay tests.

Run A uses the frozen original inputs and the original package's categorized filing details. Run B uses the separately timestamped capture31 folder. The supplement has two accepted digests for the private source and the sanitized equivalent. Only the sanitized file ships. Sources are extracted public measurement fields and structured filing facts. This archive omits provider HTML, private headers, the live filing cache and unneeded personal text. Inputs are sufficient for the offline calculation. The collection modules are supplied for code review only. Do not run capture.py, supplement.py or v31_capture.py during replay. Dashboard live fetches require separate configuration.

validation/v31_manifest.json records evidence hashes, capture details, code digest and settings. CHECKSUMS.sha256 describes the delivered files before regeneration. These are integrity checks and do not independently establish a source's publication date.
"""


def digest(raw):
    return sha256(raw).hexdigest()


def read_csv(name):
    with open(name,encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def brief(rows):
    text=PROMPT+"""## Review scope

This standalone brief reports both real captures, the full mathematical guide, the disposition of all findings, numerical checks and future experiments. The separate ZIP supplies the evidence and scripts for a direct replication. A reviewer using this document alone should label conclusions that require access to raw inputs. All funds below share a 19 December 2026 report date. A and B identify the original and refreshed captures. Scores below are rounded for reading.

| Run | ETF | Original | Measured | v2 | v3 | v3.1 | Observed | Coverage | Ceiling | v3.1 rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for row in rows:
        if row["Sample"]!="Real":
            continue
        cells=[row["Run"],row["ETF"]]+[format(float(row[x+" Score"]),".4f") for x in
                                           ("Original v1","Measured v1","v2","v3","v3.1")]
        cells+=[format(float(row["Observed"]),".4f"),format(float(row["v3.1 Coverage"]),".2%"),
                format(float(row["v3.1 Ceiling"]),".2%"),format(float(row["v3.1 Rank"]),"g")]
        text+="| "+" | ".join(cells)+" |\n"
    for doc in DOCS:
        cleaned=re.sub(r"\[([^\]]+)\]\((?!https?://)[^)\n]+\)",r"\1",doc.read_text(encoding="utf-8-sig"))
        text+="\n---\n\n"+cleaned.strip()+"\n"
    return text


def screen(name,raw):
    if name.endswith(".gz"):
        raw=gzip.decompress(raw)
    if name.endswith((".xlsx",".zip")):
        with ZipFile(io.BytesIO(raw)) as bundle:
            for key in bundle.namelist():
                screen(key,bundle.read(key))
        return
    if name.endswith((".png",".jpeg",".bin")):
        return
    sensitive=rb"[\w.+-]+@[\w-]+\.[\w.-]+|[A-Z]:[\\/]Users[\\/]|BEGIN [A-Z ]*PRIVATE KEY"
    if re.search(sensitive,raw,re.I):
        raise ValueError("Review private information in "+name)
    if re.search(rb'(?:password|secret|api[_-]?key|access[_-]?token|authorization)\W{1,6}[\w+/=-]{12,}',raw,re.I):
        raise ValueError("Review credentials in "+name)


def package():
    assert digest(LEGACY.read_bytes())=="897029109d3395f02745ad683c5412474aeabaae5ffbbce6bcb1f1fcd4517048"
    assert digest(Path("validation/verify_etf_v3.py").read_bytes())=="10ef63906405a02c251e7eaa8699285f855a99698be9a1e038d2df2b11af987e"
    rows=read_csv(SCORES)
    with ZipFile(LEGACY) as z:
        files={key:z.read(key) for key in z.namelist() if not key.endswith(".py") or key=="src/config.py"}
    for name in ("ETF_SCORE_COMPARISON.csv", "ETF_COMPONENT_COMPARISON.csv"):
        files[f"outputs/etf-v3-{DAY}/{name}"] = files.pop(name)
    files.update({"00_START_HERE.md":GUIDE.encode(),LEGACY.as_posix():LEGACY.read_bytes()})
    for folder in ("tests","components","data","validation","src"):
        files[folder+"/__init__.py"]=b""
        if folder!="src":
            for item in sorted(Path(folder).glob("*.py")):
                if item.name!="fund_overlap.py":
                    files[item.as_posix()]=item.read_bytes()
    # The review ZIP keeps its flat Markdown layout and root-relative links.
    for doc in [*DOCS,REVIEWS/"ETF_V3_Independent_Audit.md"]:
        files[doc.name]=re.sub(rb"\]\((?:\.\./|reviews/)",b"](",doc.read_bytes())
    for name in ["app.py","requirements.txt",
                 SCORES,COMPONENTS,"validation/v31_baseline.json.gz","validation/regression31.json",BOOK.as_posix()]:
        files[name]=Path(name).read_bytes()
    capture=Path("validation/capture31-"+DAY)
    for source in sorted(capture.glob("*.json.gz")):
        files[source.as_posix()]=source.read_bytes()
    entities=[r for r in rows if r["Run"]=="B"]
    evidence={n:[digest(b)] for n,b in files.items() if n.startswith("validation/") and n.endswith((".gz",".json"))
              and n!="validation/regression31.json"}
    local=digest(Path(SUPP).read_bytes())
    if local not in evidence[SUPP]:
        evidence[SUPP].append(local)
    code={k:digest(v) for k,v in files.items() if k.endswith(".py")}
    manifest=dict(report_date=DAY,universe=sorted(r["ETF"] for r in entities),settings=asdict(CFG),
                  capture_B=json.loads(gzip.decompress(files[(capture/"cutoff.json.gz").as_posix()])),
                  cutoffs_A={r["ETF"]:r["Cutoff"] for r in rows if r["Run"]=="A" and r["Sample"]=="Real"},
                  revision=digest(json.dumps(code,sort_keys=True).encode()),code=code,evidence=evidence,
                  formulas={r["Formula"]:r["Config hash"] for r in read_csv(COMPONENTS)})
    files["validation/v31_manifest.json"]=json.dumps(manifest,sort_keys=True,indent=2).encode()
    files[BRIEF.name]=brief(rows).encode()
    for name,raw in files.items():
        screen(name,raw)
    Path("validation/v31_manifest.json").write_bytes(files["validation/v31_manifest.json"])
    BRIEF.write_bytes(files[BRIEF.name])
    files["CHECKSUMS.sha256"]="".join(f"{digest(raw)}  {name}\n" for name,raw in sorted(files.items())).encode()
    with ZipFile(ARCHIVE,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(files.items()):
            z.writestr(n,b)
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
    print("Checked",len(files),"files.",ARCHIVE,ARCHIVE.stat().st_size,"bytes")


if __name__=="__main__":
    package()
