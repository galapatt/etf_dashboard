"""Render the dated research tables. No live connections or external formulas."""
from functools import lru_cache
import textwrap

import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

NAVY, TEAL, BLUE = "#17324C", "#08796B", "#275B8C"
LIGHT, GRAY, GOLD = "#E1F4EF", "#50647A", "#A75B13"
DATES = {"Report Date","Price through","Start","Through","Peak","Trough"}
PCT = {"Return","Selected return","CAGR","Drawdown","Volume percentile","Below 80%","Top ten","Held weight",
       "Portfolio coverage","Available metrics","Base allocation","Coverage","Coverage change","Mean coverage",
       "At zero","At ten","Components at zero","Components at ten","Clipped","Clipped legs","Unavailable share"}
INTS = {"N","Distinct","Matched","Class changes","Ranks moved","Observed cells","Holdings","Rate days","Fallback days",
        "Reference N","Sessions","Awards","Market trades","Other compensation","Unverified trades","Constructive",
        "Mixed / Positive","Neutral / Watch","Caution","Unavailable","Scale"}
CHANGES = {"v3 minus Measured v1","v3 minus v2","SD change","Gain size","Loss size","Rank Change","Rank change vs v2"}
GUIDES = {
 "Comparison":"One line per fund. Rank 1 is highest within each sample. Positive changes mean a climb from Measured v1.",
 "Statistics":"Sample SD and inclusive percentiles. Clipping uses observed components with positive coefficients. Last five columns count classifications.",
 "Model pairs":"Matched scores only. Gains, losses and rank moves run from the first model to the second. Tied ranks use their average.",
 "Components":"Add each model’s contributions to 5. Delta columns subtract the indicated model’s contribution from v3.",
 "Evidence":"Real inputs use a three-year display period. Daily USD is the median of 20 sessions. Missing fields are blank.",
 "Sensitivity":"A–G replace just one part of v2. H combines the changes. Other rows compare eligible variants with strict v3.",
 "Matched trials":"Matched replays of each flow or trend option against its own baseline. The holiday test excludes flat off-session rows only.",
 "Saturation":"Each valid fund, issuer and factor counts once per scale. Distinct counts use ten decimal places to suppress numerical noise.",
 "Associations":"Univariate relationships with each composite. Fundamental coverage uses the same fixed metric weights for all four models.",
 "Component pairs":"Upper triangle of the observed component matrices. Each pair has its own N. Correlations are blank for constant or absent inputs.",
 "Fundamentals":"v3 evidence per metric. Portfolio coverage uses each constituent’s fraction of the whole ETF.",
 "Trials":"Frozen scenario outputs. Flow rates use percentage units and acceleration uses percentage points. Absent inputs are excluded from comparisons.",
 "Signals":"Raw factors are in source units. Signal runs from −1 to +1. Scores are clipped after applying each multiplier.",
}


def publish(tables,path):
    with xlsxwriter.Workbook(path,{"strings_to_urls":False,"strings_to_formulas":False}) as book:
        book.set_properties({"title":"ETF scoring validation","comments":"Frozen research snapshot"})
        def style(**kwargs):
            return book.add_format({"font_name":"Arial","font_size":10,"font_color":NAVY,"valign":"vcenter",**kwargs})
        title = style(bold=True,font_size=18)
        subtitle = style(font_color=GRAY,text_wrap=True)
        header = style(bold=True,font_color="white",bg_color=NAVY,text_wrap=True)
        band = style(bold=True,font_color="white",bg_color=TEAL)
        link = style(font_color=BLUE,underline=True)
        review = style(bg_color="#FFF0DB",font_color=GOLD)
        green = style(bg_color=LIGHT,font_color=TEAL)
        @lru_cache(None)
        def cell(kind,odd,wrap=False):
            return style(num_format=kind,bg_color="#F1F6FA" if odd else "#FFFFFF",text_wrap=wrap)
        def sheet(name,colour=BLUE):
            ws = book.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.set_tab_color(colour)
            ws.set_zoom(85)
            ws.set_landscape()
            ws.fit_to_pages(1,0)
            ws.set_margins(.3,.3,.5,.5)
            ws.set_footer("&LETF model validation&R&P / &N")
            ws.set_column(0,0,2.5)
            ws.set_row(0,9)
            ws.set_row(1,34)
            return ws

        first = sheet("Overview",TEAL)
        first.set_column(1,1,21)
        first.set_column(2,8,15)
        first.merge_range("B2:I2","ETF scoring   /   Experimental v3",title)
        real = tables["Comparison"].query("Sample == 'Real'")
        day = real["Report Date"].iloc[0]
        sizes = tables["Comparison"]["Sample"].value_counts()
        first.merge_range("B3:I3",f"{day}    •    {len(real)} real funds    /    {sizes['Regression']} regression examples    /    {sizes['Stress']} stress cases    •    Measured v1 remains the default",subtitle)
        first.set_row(2,23)
        first.write_row("B5",["Real funds","N","Mean","Median","Sample SD","Coverage","Below 80%","Clipped"],header)
        first.set_row(4,25)
        models = tables["Statistics"].query("Sample == 'Real'")
        for i,(_,model) in enumerate(models.iterrows()):
            first.write(i+5,1,model.Model,cell("General",i%2))
            first.set_row(i+5,23)
            for j, field in enumerate(["N","Mean","Median","SD","Mean coverage","Below 80%","Clipped"]):
                source = xl_col_to_name(tables["Statistics"].columns.get_loc(field)+1)
                fmt = "0" if j==0 else "0.000" if j<4 else "0.0%"
                first.write_formula(i+5,j+2,f"=Statistics!{source}{i+6}",cell(fmt,i%2),float(model[field]))
        first.set_row(10,22)
        first.merge_range("B11:I11","What changed in the real sample",band)
        arms = tables["Sensitivity"].query("Sample == 'Real' and Test == 'Isolation'")
        largest = arms.iloc[:-1].sort_values("Mean abs").iloc[-1]
        changes = arms.iloc[-1]
        evidence = tables["Evidence"].query("Sample == 'Real'")
        floors = evidence["Volume percentile"].eq(0).sum()
        trades = evidence["Market trades"].sum()
        flows = tables["Components"].query("Sample == 'Real' and Component == 'Net Flows'")
        valid = flows["v3 Reliability"].gt(0).sum()
        observations = [
            ("Largest effect",f"{largest['Variant'][3:]} moved scores by {largest['Mean abs']:.3f} points on average in isolation."),
            ("Classification",f"{changes['Class changes']:.0f} funds changed labels from v2. The rank correlation was {changes['Spearman']:.3f}."),
            ("Coverage",f"{int(real.Review.sum())} of {len(real)} v3 scores need review. {valid} funds passed both flow window checks."),
            ("Data limits",f"The volume reference puts {floors} funds at the floor. The sample includes {trades} verified market trades."),
            ("Interpretation","This single capture measures score differences. It cannot establish predictive performance."),
        ]
        for i,(name,detail) in enumerate(observations,11):
            first.set_row(i,30)
            first.write(i,1,name,style(bold=True,font_color=TEAL))
            first.merge_range(i,2,i,8,detail,subtitle)
        first.merge_range("B18:I18","Real funds    /    Each score uses the same report date",band)
        chart = book.add_chart({"type":"column"})
        for col,label,colour in [("F","Measured v1","#829CB4"),("G","v2",BLUE),("H","v3",TEAL)]:
            chart.add_series({"name":label,"categories":f"=Comparison!$C$6:$C${5+len(real)}",
                              "values":f"=Comparison!${col}$6:${col}${5+len(real)}",
                              "fill":{"color":colour},"border":{"none":True},"gap":65})
        chart.set_y_axis({"min":0,"max":10,"num_format":"0","major_unit":2,"major_gridlines":{"visible":True,"line":{"color":"#E3EAF1"}}})
        chart.set_x_axis({"num_font":{"size":9}})
        chart.set_legend({"position":"bottom"})
        chart.set_chartarea({"border":{"none":True}})
        chart.set_size({"width":876,"height":272})
        first.insert_chart("B19",chart)
        first.merge_range("B34:I34","Explore the evidence",band)
        for idx,name in enumerate([*GUIDES,"Sources"],34):
            first.write_url(idx,1,f"internal:'{name}'!B2",link,name)
            first.merge_range(idx,2,idx,8,GUIDES.get(name,"Sources, units and reproduction instructions."),subtitle)
            first.set_row(idx,30)
        first.freeze_panes(3,1)

        for name, guide in GUIDES.items():
            frame = tables[name].copy()
            ws = sheet(name, TEAL if name in ("Comparison","Statistics","Model pairs") else BLUE if name in
                       ("Components","Evidence","Component pairs","Associations","Fundamentals") else GOLD)
            stop = min(8,len(frame.columns))
            ws.merge_range(1,1,1,stop,"ETF scoring   /   "+name,title)
            ws.merge_range(2,1,2,stop,guide,subtitle)
            ws.set_row(2,34)
            ws.set_row(4,46)
            ws.freeze_panes(5,4 if "ETF" in frame else 3)
            ws.repeat_rows(0,4)
            ws.write_row(4,1,list(frame.columns),header)
            ws.autofilter(4,1,len(frame)+4,len(frame.columns))
            widths = {}
            for j,k in enumerate(frame,1):
                width = max(14,min(25,len(k)//2+8))
                if frame[k].dtype=="object":
                    width = max(width,min(48, max(frame[k].fillna("").astype(str).map(len),default=0)+3))
                if k in DATES:
                    width = 16
                if k.endswith("USD"):
                    width = 21
                if k in ("Rank Change","Rank change vs v2"):
                    width = 17
                widths[k] = width
                ws.set_column(j,j,width)
                if k in CHANGES or k.startswith("Delta vs "):
                    for criteria,fmt in [(">",green),("<",review)]:
                        ws.conditional_format(5,j,len(frame)+4,j,{"type":"cell","criteria":criteria,"value":0,"format":fmt})
                if k in ("Pearson","Spearman","Size rho"):
                    ws.conditional_format(5,j,len(frame)+4,j,{"type":"3_color_scale","min_type":"num","min_value":-1,
                             "mid_type":"num","mid_value":0,"max_type":"num","max_value":1,
                             "min_color":"#F4CBAD","mid_color":"#FFFFFF","max_color":"#80CDBE"})
                if k=="v3 Effective Coverage":
                    ws.conditional_format(5,j,len(frame)+4,j,{"type":"cell","criteria":"<","value":.8,"format":review})
            for i, row in enumerate(frame.itertuples(index=False,name=None),5):
                height = 21
                for j,(k,v) in enumerate(zip(frame,row),1):
                    if pd.isna(v):
                        ws.write_blank(i,j,None,cell("General",i%2))
                        continue
                    if k in DATES:
                        ws.write_datetime(i,j,pd.Timestamp(v).to_pydatetime(),cell("yyyy-mm-dd",i%2))
                        continue
                    if isinstance(v,str):
                        lines = len(textwrap.wrap(v,max(10,int(widths[k]*.9))))
                        height = max(height,min(300,lines*15+6))
                        ws.write_string(i,j,v,cell("General",i%2,lines>1))
                        continue
                    kind = "0.0000"
                    if k in PCT or k.endswith((" coverage"," Coverage","Coefficient","Reliability")):
                        kind = "0.00%"
                    elif k=="Expense ratio":
                        kind = "0.000%"
                    elif k.endswith("USD"):
                        kind = '"$"#,##0.00'
                    elif k in INTS:
                        kind = "#,##0"
                    elif "Rank" in k or k in ("Max move","Climb size","Fall size"):
                        kind = "0.0"
                    elif k in CHANGES or k.startswith("Delta vs ") or k.endswith("Contribution"):
                        kind = "+0.0000;-0.0000;0.0000"
                    formula = None
                    if name=="Comparison":
                        formulas = {"v3 minus Measured v1":"H@-F@","v3 minus v2":"H@-G@",
                                    "Rank Change":"M@-O@","Rank change vs v2":"N@-O@"}
                        formula = formulas.get(k)
                    if name=="Components" and k.startswith("Delta vs "):
                        def col(field):
                            return xl_col_to_name(frame.columns.get_loc(field)+1)
                        formula = col("v3 Contribution")+"@-"+col(k[9:]+" Contribution")+"@"
                    if formula:
                        ws.write_formula(i,j,"="+formula.replace("@",str(i+1)),cell(kind,i%2),v)
                    else:
                        ws.write(i,j,v,cell(kind,i%2))
                ws.set_row(i,height)
        ws = sheet("Sources",GRAY)
        ws.set_column("B:B",25)
        ws.set_column("C:C",68)
        ws.set_column("D:D",44)
        ws.merge_range("B2:D2","Evidence and reproducibility",title)
        ws.write_row("B5",["Source or term","Use and limitations","Reference"],header)
        ws.set_row(4,24)
        items = [
            ("Universe","ETFs listed in the application notebook at capture. Samples remain separate in all rankings.","fund_overlap.ipynb"),
            ("Yahoo Finance","Adjusted closes, closing dollar volume, disclosed fees, profile, holdings and issuer inputs.","https://finance.yahoo.com/"),
            ("ETFdb","USD history and published totals. The main replay retains off-session rejection.","https://etfdb.com/"),
            ("SEC","Form 4 filing dates matched to local accessions. P and S alone cannot establish a public venue.","https://www.sec.gov/files/form4.pdf#page=11"),
            ("Treasury","Three-month yield as a proxy. Annual decimal converted to a daily effective rate. Strictly earlier observations only.","https://home.treasury.gov/developer-notice-xml-changes"),
            ("Liquidity","Separate sector ETF reference. Same closing date and volume lookback. No spread series.","https://www.ssga.com/us/en/individual/capabilities/equities/sector-investing/select-sector-etfs"),
            ("Comparison","Scores and ranks are fixed research results. Excel formulas calculate differences from the exported scores, ranks and contributions.","ETF_SCORE_COMPARISON.csv"),
            ("Coverage","Sum each coefficient times reliability. Missing evidence adds no coverage. Review below 80%.","docs/ETF_SCORE_EXPLANATION.md"),
            ("Reproduction","Refresh all statistics and sensitivities by rerunning python -m validation.compare using the frozen files.","validation/records.py"),
            ("Limitations","The 15 real ETFs have one report date. Synthetic data check behavior. No forward test has matured.","docs/reviews/V3_ANALYTICS_REVIEW.md"),
        ]
        for i,(what,detail,source) in enumerate(items,5):
            ws.set_row(i,46)
            ws.write(i,1,what,cell("General",i%2))
            ws.write(i,2,detail,cell("General",i%2,True))
            if source.startswith("https"):
                ws.write_url(i,3,source,link,"Open source")
            else:
                ws.write_string(i,3,source,cell("General",i%2))
        ws.freeze_panes(5,1)
