"""Publish the offline validation workbook. Calculations are frozen by run, sample and formula."""
import json
import re
import datetime
import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from validation.study31 import ROOT

NAVY="#183653"
TEAL="#006F70"
BLUE="#2B5E88"
AMBER="#A05313"
SECTIONS={
    "Funds":"Five scores per ETF. Ranks use all available funds in the same run and sample.",
    "Distribution":"SD uses n − 1. Separation is the median absolute gap across unordered pairs.",
    "Pairs":"Pairwise complete observations. Positive differences favor the right column numerically.",
    "Rank changes":"Both ranks use the matched sample. A positive climb means a smaller rank number.",
    "Controls":"Run C holds specific measurements constant. Compare each row within its own sample.",
    "Components":"Each contribution is measured from five. Inactive rows preserve the common export schema.",
    "Variance":"Covariance with the composite divided by its variance. Fractions can be negative.",
    "Evidence":"Theoretical depth and actual evidence differ. Missing growth stays unavailable.",
    "Metrics":"Coverage measures the disclosed fund mass carrying each observation.",
    "Sources":"Unknown publication vintage limits historical use. Observation dates and retrieval times differ.",
    "Flows":"An eligible flow needs complete sessions, daily accounting and a matching published total.",
    "Breaks":"USD residual equals change in assets less flow and price impact. Shifts are diagnostic only.",
    "Flow trials":"Flow rates are in percent units. Marginal slopes hold beginning assets fixed.",
    "Flow sensitivity":"A, B and C in Scenario refer to verification policies. Run identifies the data capture.",
    "Insiders":"Only eligible windows enter the score. Broad purchases and sales remain diagnostic.",
    "Accounting":"Annual growth source and calculation periods for the refreshed capture.",
    "Reference":"External dollar volume medians. The prior window is the previous 20 sessions.",
    "Saturation":"Boundary share counts issuer exposures. Weighted share uses fixed factor coefficients.",
    "Tails":"Raw observations, unique by issuer within each sector. Missing sector is unclassified.",
    "Associations":"Matched count varies by attribute. Each estimate describes one cross section.",
    "Overlap":"Observed correlations exclude missing legs. Contributions include zero deviations.",
    "Incremental":"One change to v3 at a time. Trial I applies all changes together.",
    "Interactions":"Combined effect less the sum of isolated effects, in composite points.",
    "Data bridge":"A uses frozen inputs. B uses a later collection on the same report date.",
    "Quality bridge":"Sequential changes to quality contributions. Each step retains the preceding changes.",
    "Sensitivity":"Diagnostic parameter substitutions hold the remaining v3.1 inputs constant.",
    "Deletion":"Every one-fund and two-fund deletion. Negative counts trials with lower right-hand SD.",
    "Masks":"Synthetic crossed design. Vary history, trade sign, share denominator, visibility and quality.",
    "Selection":"Mirrored synthetic issuers at four disclosure depths. The final weight is split at the cutoff.",
    "Groups":"Real v3.1 scores by median splits and venue. Changes are relative to v3 in the same run.",
    "Shared":"Common exposure sums the smaller of the two disclosed fractions for each shared name.",
    "Forward":"A single date has no mature outcomes. Blank estimates indicate insufficient evidence.",
    "Regression":"The offline suite records one row for each successful test.",
    "Limitations":"Source scope, evidence gaps and interpretation limits for the two captures.",
    "Signals":"Underlying issuer values before clipping and their mapped scores.",
    "Variants":"Inputs used in the isolation and parameter experiments."
}
LIMITS=[
    ("Frozen inputs","Run A","15 ETFs, 8 regression cases and 24 stress cases. Archive dates apply to the ETFs only.","validation/inputs-2026-12-19.json.gz and supplement-2026-12-19.json"),
    ("Fresh evidence","Run B","Same report date, later capture. Three funds have deeper provider disclosures. Others retain partial feeds.","validation/capture31-2026-12-19/funds.json.gz"),
    ("Annual accounting","SEC and vendor","Annual facts require fiscal dates. Statement and quotation currencies must agree for yields.","https://www.sec.gov/search-filings/edgar-application-programming-interfaces"),
    ("Liquidity","External sample","156 current medians. No quoted spreads. SOXX is outside support. Coverage is capped at 40% for volume alone.","https://nasdaqtrader.com/Trader.aspx?id=SymbolDirDefs"),
    ("Filings","SEC Form 4","Purchase and sale codes alone do not establish the venue. The primary real signal is neutral or unavailable.","https://www.sec.gov/files/form4.pdf"),
    ("Reconciliation","ETFdb","Seven unresolved identities. Both total and accounting checks must pass.","Flows and Breaks"),
    ("Prices and rates","Adjusted close","The dated annual series is a proxy. Original publication vintages are incomplete.","validation/capture31-2026-12-19/rates.json.gz"),
    ("Interpretation","Cross section","One date and overlapping constituents limit generalization. No estimates of predictive power.","Forward and Deletion"),
    ("Verification","Offline tests","A passed test verifies only the stated case. The independent verifier checks formulas and inputs separately.","verify_etf_v31.py and validation/regression31.json")
]


def publish(tables,path):
    tables=dict(tables)
    tables["Regression"]=pd.DataFrame(json.loads((ROOT/"regression31.json").read_text()))
    tables["Limitations"]=pd.DataFrame(LIMITS,columns=["Topic","Basis","Constraint","Source"])
    assert set(tables)==set(SECTIONS),set(tables)^set(SECTIONS)
    path.parent.mkdir(exist_ok=True,parents=True)
    book=xlsxwriter.Workbook(path,{"strings_to_formulas":False,"strings_to_urls":False})
    book.set_properties({"title":"ETF model validation  |  19 December 2026","author":"Model validation"})
    def fmt(**kw):
        return book.add_format({**dict(font_name="Calibri",font_size=11,font_color=NAVY,valign="vcenter"),**kw})
    title=fmt(font_size=19,bold=True)
    intro=fmt(font_color="#445F76",text_wrap=True)
    header=fmt(bold=True,bg_color=NAVY,font_color="white",text_wrap=True,align="left",indent=1)
    line=fmt(bold=True,font_color=TEAL,font_size=13)
    accent=fmt(bg_color="#D9F3ED",bold=True,font_color=TEAL,indent=1)
    warning=fmt(bg_color="#FFF0D9",font_color="#81400A",text_wrap=True,indent=1,bold=True)
    cache={}
    def style(kind,stripe=0):
        if (kind,stripe) not in cache:
            props={"bg_color":("#FFFFFF","#EFF5F9")[stripe]}
            if kind in ("text","wrap","id"):
                props.update(align="left",indent=1,text_wrap=kind=="wrap",bold=kind=="id")
            else:
                props.update(num_format={"dec":"0.0000;[Red](0.0000);0.0000","pct":"0.00%;[Red](0.00%);0.00%",
                    "usd":'#,##0.00;[Red](#,##0.00);0.00',"int":"#,##0","date":"dd mmm yyyy"}[kind],
                    align="right",indent=1)
            cache[(kind,stripe)]=fmt(**props)
        return cache[(kind,stripe)]
    front=book.add_worksheet("Summary")
    front.hide_gridlines(2)
    front.set_tab_color(TEAL)
    front.set_column("A:A",2.5)
    front.set_column("B:B",21)
    front.set_column("C:J",14)
    front.set_default_row(20)
    front.set_row(1,34)
    front.merge_range("B2:J2","ETF scoring    /    Five-model validation",title)
    front.merge_range("B3:J3","19 December 2026    •    15 real funds    /    2 captures    /    1 report date",intro)
    front.set_row(4,32)
    front.merge_range("B5:J5","Keep Measured v1 as the default. No fund meets 80% coverage in v3.1. Forward outcomes have yet to mature.",warning)
    front.merge_range("B7:J7","Frozen and refreshed evidence",line)
    front.write_row("B8",["Model","A mean","B mean","A SD","B SD","A coverage","B coverage","A can pass","B can pass"],header)
    front.set_row(7,32)
    dist=tables["Distribution"]
    models=dist.Model.unique()
    for i,m in enumerate(models):
        front.write(8+i,1,m,accent if m=="v3.1" else style("id",i%2))
        for j,k in enumerate(("Mean","SD","Coverage","Can pass")):
            for off,run in enumerate(("A","B")):
                index=dist.index[(dist.Sample=="Real")&(dist.Model==m)&(dist.Run==run)].item()
                ref=xl_col_to_name(dist.columns.get_loc(k)+1)+str(index+6)
                front.write_formula(8+i,j*2+2+off,"=Distribution!"+ref,style(("dec","dec","pct","int")[j],i%2),dist.at[index,k])
    front.merge_range("B15:J15","A uses the original archive. B uses refreshed inputs. Can pass counts theoretical ceilings at or above the review threshold.",intro)
    front.set_row(14,32)
    for pos,cols,label,percent in [("B17",[6,7],"Effective coverage",True),("F17",[4,5],"Score dispersion",False)]:
        chart=book.add_chart({"type":"column"})
        for col,source,color in zip(cols,["A  Frozen","B  Refreshed"],[BLUE,"#0B9484"]):
            chart.add_series({"name":source,"categories":["Summary",8,1,12,1],"values":["Summary",8,col,12,col],
                              "fill":{"color":color},"border":{"none":True},"gap":60})
        chart.set_title({"name":label,"name_font":{"color":NAVY,"size":12}})
        chart.set_y_axis({"min":0,"max":1 if percent else 1.2,"num_format":"0%" if percent else "0.0",
                          "major_gridlines":{"visible":True,"line":{"color":"#DDE7F0"}}})
        chart.set_x_axis({"num_font":{"size":9}})
        chart.set_legend({"position":"bottom","font":{"size":10}})
        chart.set_chartarea({"border":{"none":True}})
        chart.set_size({"width":430 if percent else 485,"height":238})
        front.insert_chart(pos,chart)
    front.merge_range("B27:J27","Reading the comparison",line)
    for row,(key,text) in enumerate([("Funds","Filter Run and Sample before comparing ranks. The CSV files preserve full precision."),
        ("Controls","Run C replaces trend and risk contributions on matched funds. The original matched rank correlation is 0.992857."),
        ("Flows","Eight funds reconcile. Seven have matching published totals and contradictory daily accounting."),
        ("Data bridge","Separate calculation changes on frozen inputs from the effect of the later capture."),
        ("Forward","No eligible dates at three, six or twelve months. An empty estimate differs from zero.")],28):
        front.write_url("B"+str(row),"internal:'"+key+"'!B2",accent,key)
        front.merge_range(f"C{row}:J{row}",text,intro)
        front.set_row(row-1,29)
    front.set_landscape()
    front.fit_to_pages(1,1)
    front.print_area("A1:J33")
    for idx,(sheet,desc) in enumerate(SECTIONS.items()):
        df=tables[sheet].reset_index(drop=True)
        ws=book.add_worksheet(sheet)
        ws.hide_gridlines(2)
        ws.set_tab_color([TEAL,BLUE,AMBER,"#596782"][min(3,idx//9)])
        ws.set_column(0,0,2.5)
        ws.set_default_row(19)
        ws.set_row(1,32)
        ws.set_row(2,34)
        ws.set_row(4,39)
        ws.merge_range(1,1,1,min(len(df.columns),8),sheet,title)
        ws.merge_range(2,1,2,min(len(df.columns),8),desc,intro)
        ws.write_row(4,1,list(df.columns),header)
        ws.freeze_panes(5,4 if "Sample" in df else 2)
        ws.autofilter(4,1,4+len(df),len(df.columns))
        widths={}
        for j,k in enumerate(df,1):
            text=df[k].dropna().astype(str)
            width=max(13,min(44,len(k)+5))
            if not pd.api.types.is_numeric_dtype(df[k]):
                width=max(width,min(54,(text.str.len().max() if len(text) else 0)+5))
            if k in ("ETF","Run","Sample"):
                width={"ETF":15,"Run":10,"Sample":16}[k]
            if k in ("Source","Constraint","Check","Contrast","Detail","Periods and basis"):
                width=65
            if any(term in k.lower() for term in ["usd","aum","volume","residual"]) or k=="flow":
                width=max(width,24)
            if k in ("Date","Start","End","As Of","Available","end","start","Report Date","aum_date","first_failure"):
                width=max(width,19)
            widths[k]=width
            ws.set_column(j,j,width)
            if k in ("Coverage","v3.1 Coverage","Reliability","Mean effective","Boundary share","Quality coverage"):
                ws.conditional_format(5,j,4+len(df),j,{"type":"data_bar","min_type":"num","max_type":"num",
                                        "min_value":0,"max_value":1,"bar_color":"#8ED7C8","bar_solid":True})
        for i,record in enumerate(df.to_dict("records"),5):
            height=19
            for j,(k,x) in enumerate(record.items(),1):
                if pd.isna(x):
                    continue
                if isinstance(x,str):
                    kind="id" if k in ("ETF","Model","Run") else "text"
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}",x):
                        x=datetime.date.fromisoformat(x)
                        kind="date"
                    elif len(x)>widths[k]-3:
                        kind="wrap"
                        height=max(height,min(210,17*(2+int(len(x)/max(10,widths[k]-6)))))
                elif isinstance(x,bool):
                    kind="text"
                    x="Yes" if x else "No"
                elif isinstance(x,int):
                    kind="int"
                elif k.lower().endswith(("coverage","ceiling","share","coefficient","reliability")) or k in (
                    "Nominal","Return","Drawdown","Attainable","Top ten","Available metrics","Expense","Depth",
                    "Variance fraction","Mean effective","Review threshold","Weight","Volume percentile","Visibility",
                    "Coverage change","Saturation change","Clipped legs","History","Effective mass"):
                    kind="pct"
                elif any(z in k.lower() for z in ("usd","residual","dollar volume")) or k in ("Prior median","aum","flow"):
                    kind="usd"
                else:
                    kind="dec"
                s=style(kind,(i-5)%2)
                if sheet=="Funds" and k.startswith("Change vs "):
                    left=k.removeprefix("Change vs ")+" Score"
                    other=xl_col_to_name(df.columns.get_loc(left)+1)
                    ws.write_formula(i,j,f"=J{i+1}-{other}{i+1}",s,x)
                elif sheet=="Components" and k=="Effective coefficient":
                    ws.write_formula(i,j,f"=I{i+1}*J{i+1}",s,x)
                else:
                    ws.write(i,j,x,s)
            if height>19:
                ws.set_row(i,height)
        ws.set_landscape()
        ws.repeat_rows(0,4)
        ws.fit_to_pages(max(1,len(df.columns)//9),0)
    book.close()
