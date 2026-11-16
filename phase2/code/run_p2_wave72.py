# -*- coding: utf-8 -*-
"""
Wave 72 (EXP2-0217 ledger + EXP2-0218 diagnosis), CPI Phase 2.
Step 1: CA SERFF filings (idx 251-272) parsed locally with pdftotext -layout;
        results embedded below (verified by manual spot-checks of the text).
Step 2: unified ledger serff_ledger_full.csv = OH draft (141) + CA WARFF draft (14)
        + CA SERFF (6), with metadata joins from the SERFF Filing Access
        summary-screen inventory (browser report) for OH rows.
Step 3: EXP2-0218 pre-registered monthly aggregation + item diagnosis.
"""
import json, re
import numpy as np
import pandas as pd
from pathlib import Path

P2 = Path(__file__).resolve().parent
UNIFIED_COLS = ["state","insurer","serff_tracking","filing_ref","filing_type","program",
                "subtype","submitted_date","disposition_date","disposition_status",
                "eff_new","eff_renewal","pct_overall","premium_usd","policyholders",
                "source_document","notes"]

# ---------------------------------------------------------------- Step 1
# CA SERFF extraction (pdftotext -layout of idx251-272 in
# ~/workspace/browser_downloads/sess-3816506637/). Effective dates are the
# Change Sheet footer "Effective: <date> NB & RNL" (single date for new and
# renewal; identical on the main and per-program Change Sheets). Overall %
# is the statewide rate change stated in the CA Filing Memo.
CA_SERFF = [
 dict(state="CA", insurer="GEICO", serff_tracking="GECC-133722056", filing_ref="2023-386",
      filing_type="Rate/Rule", program="386-Auto Rate/Rule", subtype="PPA",
      submitted_date="2023-06-28", disposition_date="2023-12-28", disposition_status="Approved",
      eff_new="2024-04-30", eff_renewal="2024-04-30", pct_overall=12.8,
      premium_usd=None, policyholders=None,
      source_document="252-Change_Sheet.pdf; 256-CA_Filing_Memo.pdf",
      notes="Change Sheet footer 'Effective: 04/30/2024 NB & RNL' (single date, new and renewal); Affinity/Professional/Skilled Change Sheets (idx253-255) show the identical date. Cover letter proposed implementation 2023-12-01. Memo: GE/GI/GC 'propose to take a 12.8% statewide rate change'. 4 GEICO companies."),
 dict(state="CA", insurer="GEICO", serff_tracking="GECC-133274260", filing_ref="2022-252",
      filing_type="Rate", program="252-Auto Rate", subtype="PPA",
      submitted_date="2022-06-06", disposition_date="2022-12-07", disposition_status="Approved",
      eff_new="2023-01-20", eff_renewal="2023-01-20", pct_overall=6.9,
      premium_usd=None, policyholders=None,
      source_document="258-Change_Sheet.pdf; 259-CA_Filing_Memo.pdf",
      notes="Change Sheet footer 'Effective: 01/20/2023 NB & RNL'. Cover letter proposed implementation 2023-03-01. Memo: 6.9% statewide rate change. 4 GEICO companies."),
 dict(state="CA", insurer="GEICO", serff_tracking="GECC-133537712", filing_ref="2022-673",
      filing_type="Rate", program="673-Auto Rate", subtype="PPA",
      submitted_date="2023-01-26", disposition_date="2023-05-04", disposition_status="Approved",
      eff_new="2023-06-27", eff_renewal="2023-06-27", pct_overall=6.9,
      premium_usd=None, policyholders=None,
      source_document="261-Change_Sheet.pdf; 262-CA_Filing_Memo.pdf",
      notes="Change Sheet footer 'Effective: 06/27/2023 NB & RNL'. Cover letter proposed implementation 2023-05-01. Memo: 6.9% statewide rate change. 4 GEICO companies."),
 dict(state="CA", insurer="GEICO", serff_tracking="GECC-134122006", filing_ref="2024-264",
      filing_type="Rate", program="264-Auto Rate", subtype="PPA",
      submitted_date="2024-05-31", disposition_date="2025-08-01", disposition_status="Withdrawn",
      eff_new="2024-11-01", eff_renewal="2024-11-01", pct_overall=6.9,
      premium_usd=None, policyholders=None,
      source_document="264-Change_Sheet.pdf; 265-CA_Filing_Memo.pdf",
      notes="WITHDRAWN (disposition 2025-08-01): Change Sheet footer dates 11/01/2024 NB & RNL are the filed dates and never took effect. GEICO General only. Memo: 6.9% statewide rate change."),
 dict(state="CA", insurer="GEICO", serff_tracking="GECC-134953695", filing_ref="2026-177",
      filing_type="Rate/Rule", program="177-Auto Rate/Rule", subtype="PPA",
      submitted_date="2026-05-22", disposition_date="2026-11-04", disposition_status="Approved",
      eff_new="2026-12-17", eff_renewal="2026-12-17", pct_overall=6.9,
      premium_usd=None, policyholders=None,
      source_document="270-2026-177_CA_Change_Sheet.pdf; 271-CA_Filing_Memo.pdf",
      notes="Change Sheet footer 'Effective: 12/17/2026 NB & RNL'; Skilled/Professional/Affinity Change Sheets (idx267-269) identical. Cover letter proposed implementation 2026-10-01. Memo: GEICO Protection 'proposes to implement a 6.9% statewide rate change'. GEICO Protection only."),
 dict(state="CA", insurer="Progressive", serff_tracking="PRGS-132127313", filing_ref="",
      filing_type="Rate", program="CA Select Rate Filing", subtype="PPA",
      submitted_date="2020-02-07", disposition_date="2020-08-24", disposition_status="Withdrawn",
      eff_new="2020-07-01", eff_renewal="2020-07-01", pct_overall=6.9,
      premium_usd=None, policyholders=None,
      source_document="272-Select_Rate_Filing_Memo.pdf",
      notes="WITHDRAWN (disposition 2020-08-24): no Change Sheet in the download set; dates are the Filing Memo's proposed implementation ('overall 6.9% increase ... to be implemented on July 1, 2020'; overall change at maximum indication +13.0%) and never took effect. Progressive Select only."),
]
ca_serff = pd.DataFrame(CA_SERFF, columns=UNIFIED_COLS)
ca_serff.to_csv(P2 / "ca_serff_ledger.csv", index=False)

# ---------------------------------------------------------------- Step 2
# OH metadata joins from the SERFF Filing Access summary-screen inventory
# (browser report): tracking #, submitted, disposition, status, subtype class.
# key: GEICO state File No. -> (tracking, submitted, disposition, status, subtype, filing_type)
GEICO_JOIN = {
 "2022-067": ("GECC-133163087","2022-02-28","2022-04-20","FILED","Motorcycle","Rate/Rule"),
 "2019-087": ("GECC-131860412","2019-03-15","2019-03-22","FILED","Motorcycle","Rate"),
 "2024-146C": ("GECC-134230195","2024-09-04","2025-01-17","FILED","PPA","Rate/Rule"),
 "2019-295": ("GECC-132119648","2019-10-22","2019-11-14","FILED","Motorcycle","Rate/Rule"),
 "2023-303": ("GECC-133664409","2023-05-09","2023-07-06","FILED","Motorcycle","Rate"),
 "2022-384": ("GECC-133347359","2022-08-03","2022-08-31","FILED","Motorcycle","Rate"),
 "2024-146": ("GECC-134056918","2024-04-04","2024-11-14","FILED","PPA","Rate/Rule"),
 "2022-008": ("GECC-133110819","2022-01-21","2022-02-11","FILED","PPA","Rate/Rule"),
 "2025-048": ("GECC-134428663","2025-02-24","2025-03-25","FILED","PPA","Rate"),
 "2025-171": ("GECC-134589418","2025-07-08","2025-08-08","FILED","PPA","Rate/Rule"),
 "2023-195": ("GECC-133624289","2023-04-06","2023-06-06","FILED","PPA","Rate/Rule"),
 "2020-274": ("GECC-132547739","2020-10-16","2020-12-07","FILED","PPA","Rate/Rule"),
 "2026-002": ("GECC-134797630","2026-01-14","2026-04-07","FILED","Recreational Vehicle","Rate/Rule"),
 "2025-010": ("GECC-134383583","2025-01-21","2025-02-07","FILED","Recreational Vehicle","Rate"),
 "2025-016": ("GECC-134388078","2025-02-12","2025-03-27","FILED","PPA","Rate/Rule"),
 "2019-022": ("GECC-131816605","2019-02-12","2019-02-15","FILED","PPA","Rate/Rule"),
 "2025-083": ("GECC-134521478","2025-05-07","2025-06-20","FILED","Motorcycle","Rate/Rule"),
 "2026-102": ("GECC-134888669","2026-04-02","2026-05-07","FILED","PPA","Rate/Rule"),
 "2024-135": ("GECC-134035614","2024-03-22","2024-06-06","FILED","PPA","Rate/Rule"),
 "2020-175": ("GECC-132528907","2020-09-15","2020-10-14","FILED","PPA","Rate/Rule"),
 "2022-188": ("GECC-133250394","2022-05-11","2022-07-28","FILED","PPA","Rate"),
 "2025-199": ("GECC-134614304","2025-07-29","2025-08-12","FILED","PPA","Rate/Rule"),
 "2026-205": ("GECC-134965692","2026-06-04","2026-06-25","FILED","PPA","Rate"),
 "2026-206": ("GECC-134967308","2026-06-10","2026-08-19","FILED","PPA","Rate/Rule"),
 "2026-301": ("GECC-135071590","2026-09-08","","Pending","Recreational Vehicle","Rate/Rule"),
 "2021-318": ("GECC-132987871","2021-09-27","2021-10-19","FILED","PPA","Rate"),
 "2026-336": ("GECC-135094877","2026-09-21","2026-10-14","FILED","PPA","Rate/Rule"),
 "2025-338": ("GECC-134725147","2025-11-03","2026-02-20","FILED","PPA","Rate"),
 "2023-401": ("GECC-133718248","2023-06-30","2023-07-31","FILED","PPA","Rate"),
 "2022-427": ("GECC-133371322","2022-08-29","2022-11-29","FILED","PPA","Rate/Rule"),
 "2023-572": ("GECC-133837864","2023-10-10","2023-11-15","FILED","PPA","Rate"),
 "2023-651": ("GECC-133906073","2023-12-07","2024-02-26","FILED","PPA","Rate/Rule"),
 "2022-668": ("GECC-133494666","2022-12-27","2023-01-17","FILED","PPA","Rate/Rule"),
}
# key: Progressive program code -> (tracking, submitted, disposition, status, filing_type)
PROG_JOIN = {
 "OH 202301": ("PRGS-133533165","2023-01-27","2023-06-08","FILED","Rate/Rule"),
 "OH 202502": ("PRGS-134516714","2025-06-19","2025-07-15","FILED","Rate/Rule"),
 "OH 202503": ("PRGS-134729388","2025-11-20","2026-03-02","FILED","Rate/Rule"),
 "OH 202601": ("PRGS-134879605","2026-04-16","2026-06-11","FILED","Rate/Rule"),
 "OH 201901": ("PRGS-131826296","2019-02-14","2019-03-26","FILED","Rate/Rule"),
 "OH 201903": ("PRGS-132053861","2019-08-22","2019-09-27","FILED","Rate/Rule"),
 "OH 201904": ("PRGS-132170390","2019-12-05","2020-01-16","FILED","Rate/Rule"),
 "OH 202001": ("PRGS-132419607","2020-06-18","2020-07-20","FILED","Rate"),
 "OH 202002": ("PRGS-132576973","2020-10-29","2020-12-07","FILED","Rate"),
 "OH 202101": ("PRGS-132729979","2021-02-25","2021-03-26","FILED","Rate"),
 "OH 202103": ("PRGS-132850672","2021-05-27","2021-11-18","FILED (File & Use)","Rate/Rule"),
 "OH 202104": ("PRGS-132975977","2021-09-30","2021-11-18","FILED (File & Use)","Rate"),
 "OH 202201": ("PRGS-133128639","2022-01-27","2022-03-14","FILED","Rate/Rule"),
 "OH 202202": ("PRGS-133349237","2022-08-18","2022-09-06","FILED","Rate/Rule"),
 "OH 202302": ("PRGS-133642726","2023-05-25","2023-07-11","FILED","Rate/Rule"),
 "OH 202303": ("PRGS-133883038","2023-11-30","2024-01-26","FILED","Rate/Rule"),
 "OH 202403": ("PRGS-134358271","2025-01-16","2025-02-05","FILED","Rate/Rule"),
 "OH 202602": ("PRGS-135085925","2026-10-22","","Under Review","Rate/Rule"),
 "OH MC 201804": ("PRGS-131801811","2019-02-07","2019-02-14","FILED","Rate"),
 "OH MC 202001": ("PRGS-132885487","2021-09-01","2021-11-19","FILED","Rate/Rule"),
 "OH MC 202101": ("PRGS-134067616","2024-07-31","2024-10-15","FILED","Rate/Rule"),
 "OH MC 202102": ("PRGS-134633185","2025-08-28","2025-09-26","FILED","Rate"),
 "OH MC 202103": ("PRGS-134791279","2026-02-13","2026-03-11","FILED","Rate"),
 "OH RV 202001": ("PRGS-132916125","2021-09-07","2021-11-22","FILED","Rate/Rule"),
 "OH RV 202101": ("PRGS-133778278","2024-01-18","2024-05-03","FILED","Rate/Rule"),
 "OH TT 202102": ("PRGS-134956984","2026-06-15","2026-06-17","FILED","Rate"),
}
# key: Allstate R-number -> (tracking, submitted, disposition, status)
ALLSTATE_R_JOIN = {
 "R52411": ("ALSE-132550340","2020-09-30","2020-10-29","FILED"),
 "R55036": ("ALSE-133459643","2022-11-10","2022-12-20","FILED"),
 "R52467": ("ALSE-132506758","2020-08-25","2020-10-14","FILED"),
 "R57147": ("ALSE-134289559","2024-10-18","2024-10-22","FILED"),
 "R52027": ("ALSE-132346740","2020-04-21","2020-04-29","FILED"),
 "R52445": ("ALSE-132591998","2020-11-03","2020-11-20","FILED"),
 "R60098": ("ALSE-134916776","2026-04-20","2026-05-13","FILED"),
 "R51478": ("ALSE-132094067","2019-09-24","2019-10-11","FILED"),
 "R54558": ("ALSE-133294128","2022-06-10","2022-07-06","FILED"),
 "R52823": ("ALSE-132680255","2021-01-14","2021-01-28","FILED"),
 "R51664": ("ALSE-132150330","2019-11-11","2019-12-06","FILED"),
 "R53765": ("ALSE-133039375","2021-11-03","2021-11-05","FILED"),
 "R56221": ("ALSE-133885209","2023-11-10","2023-11-28","FILED"),
 "R54357": ("ALSE-133249556","2022-05-03","2022-06-21","FILED"),
 "R55601": ("ALSE-133673985","2023-05-13","2023-07-10","FILED"),
 "R52957": ("ALSE-132966489","2021-08-31","2021-09-16","FILED"),
 "R58196": ("ALSE-134490661","2025-04-09","2025-06-02","FILED"),
 "R52824": ("ALSE-132680354","2021-01-14","2021-01-28","FILED"),
 "R58195": ("ALSE-134482207","2025-04-02","2025-05-23","FILED"),
 "R56701": ("ALSE-134077930","2024-04-22","2024-08-05","FILED"),
 "R60396": ("ALSE-134879528","2026-03-16","2026-03-27","FILED"),
 "R58457": ("ALSE-134456200","2025-03-12","2025-04-16","FILED"),
 "R59499": ("ALSE-134684339","2025-09-25","2025-09-30","FILED"),
 "R60436": ("ALSE-134764479","2026-04-09","2026-07-27","FILED"),
 "R57865": ("ALSE-134344393","2024-12-09","2025-01-13","FILED"),
 "R55630": ("ALSE-133752884","2023-07-21","2023-10-06","FILED"),
 "R59053": ("ALSE-134591448","2025-07-01","2025-07-08","FILED"),
 "R58681": ("ALSE-134502349","2025-04-21","2025-06-11","FILED"),
 "R51956": ("ALSE-132319681","2020-03-31","2020-04-16","FILED"),
 "R61324": ("ALSE-135145769","2026-10-30","","Under Review"),
 "R54356": ("ALSE-133249460","2022-05-03","2022-06-09","FILED"),
 "R50998": ("ALSE-131876749","2019-03-22","2019-04-29","FILED"),
 "R53766": ("ALSE-133039462","2021-11-03","2021-11-05","FILED"),
 "R55580": ("ALSE-133673989","2023-05-13","2023-06-26","FILED"),
 "R60704": ("ALSE-134990846","2026-06-18","2026-07-14","FILED"),
 "R52958": ("ALSE-132966598","2021-08-31","2021-09-16","FILED"),
 "R52825": ("ALSE-132680518","2021-01-14","2021-01-28","FILED"),
 "R60984": ("ALSE-135057788","2026-08-18","2026-08-31","FILED"),
}
# Allstate VPM/EGR memo programs -> (tracking, submitted, disposition); all PPA, FILED
ALLSTATE_VPM_JOIN = {
 ("VPM", "2021"): ("ALSE-132832956","2021-05-11","2021-05-25"),
 ("VPM", "2025"): ("ALSE-134494546","2025-04-12","2025-04-16"),
 ("VPM", "2024"): ("ALSE-134108567","2024-05-15","2024-05-22"),
 ("VPM", "2022"): ("ALSE-133218183","2022-04-07","2022-05-02"),
 ("VPM", "2023"): ("ALSE-133658141","2023-05-01","2023-06-05"),
 ("VPM", "2019"): ("ALSE-132010799","2019-07-12","2019-07-18"),
 ("VPM", "2020"): ("ALSE-132463129","2020-07-18","2020-07-22"),
 ("CW", "2025"): ("ALSE-134218248","2024-08-19","2024-09-25"),
 ("CW", "2021"): ("ALSE-132553967","2020-10-02","2020-10-08"),
 ("CW", "2023"): ("ALSE-133299940","2022-06-16","2022-07-13"),
 ("CW", "2020"): ("ALSE-132222412","2020-01-21","2020-01-27"),
 ("CW", "2024"): ("ALSE-133793362","2023-08-24","2023-10-12"),
 ("CW", "2022"): ("ALSE-132959016","2021-08-25","2021-09-09"),
 ("CW", "2026"): ("ALSE-134629142","2025-08-06","2025-08-22"),
}
# State Farm placeholder rows (no summary document): PPA (IV) then Motorcycle (IV),
# in browser-report order: (tracking, program, submitted, disposition, subtype)
SF_PLACEHOLDERS = [
 ("SFMA-132099889","IV-42229","2019-10-10","2019-10-18","PPA"),
 ("SFMA-132518268","IV-43232","2020-10-14","2020-10-27","PPA"),
 ("SFMA-132660811","IV-43699","2021-03-15","2021-04-08","PPA"),
 ("SFMA-133096652","IV-44602","2022-03-18","2022-04-22","PPA"),
 ("SFMA-133491630","IV-45589","2022-12-21","2023-01-10","PPA"),
 ("SFMA-133807567","IV-46346","2023-10-19","2024-01-10","PPA"),
 ("SFMA-134294047","IV-47670","2025-01-28","2025-03-07","PPA"),
 ("SFMA-134828208","IV-49941","2026-07-09","2026-09-09","PPA"),
 ("SFMA-131878006","IV-41854","2019-04-08","2019-04-10","Motorcycle"),
 ("SFMA-132308809","IV-42769","2020-04-17","2020-04-21","Motorcycle"),
 ("SFMA-132875654","IV-44170","2021-07-09","2021-07-22","Motorcycle"),
 ("SFMA-133347605","IV-45238","2022-11-01","2022-12-07","Motorcycle"),
 ("SFMA-133668854","IV-45983","2023-05-22","2023-06-07","Motorcycle"),
 ("SFMA-134076634","IV-47021","2024-05-30","2024-07-17","Motorcycle"),
]

def build_oh():
    oh = pd.read_csv(P2 / "oh_ledger_draft.csv", dtype=str).fillna("")
    rows, dropped = [], []
    sf_ph = iter(SF_PLACEHOLDERS)
    for _, r in oh.iterrows():
        # Drop the CA WARFF package (idx165, CDI 19-544) that the OH parse
        # grouped as an OH State Farm row; it is CA draft row SFMA-131795251.
        if "files(idx): 165" in r.notes and r.state == "OH":
            dropped.append(r.program)
            continue
        out = {c: "" for c in UNIFIED_COLS}
        out.update(state="OH", insurer=r.insurer, filing_type=r.filing_type,
                   program=r.program, subtype=r.subtype,
                   eff_new=r.eff_new, eff_renewal=r.eff_renewal,
                   pct_overall=r.pct_overall, source_document=r.source_document,
                   notes=r.notes, serff_tracking=r.serff_tracking,
                   submitted_date=r.submitted_date, disposition_date=r.disposition_date,
                   disposition_status=r.disposition_status.replace("Closed-FILED", "FILED")
                                        .replace("Closed - FILE & USE", "FILED (File & Use)"))
        joined = False
        if r.insurer == "GEICO":
            m = re.match(r"(\d{4}-\d{3}[A-Z]?)", r.program)
            key = m.group(1) if m else ""
            out["filing_ref"] = key
            if key in GEICO_JOIN:
                trk, sub, disp, status, subtype, ftype = GEICO_JOIN[key]
                out.update(serff_tracking=trk, submitted_date=sub, disposition_date=disp,
                           disposition_status=status, subtype=subtype, filing_type=ftype)
                joined = True
        elif r.insurer == "Progressive":
            key = re.sub(r"\s+", " ", r.program).strip()
            if key in PROG_JOIN:
                trk, sub, disp, status, ftype = PROG_JOIN[key]
                out.update(serff_tracking=trk, submitted_date=sub, disposition_date=disp,
                           disposition_status=status, filing_type=ftype)
                joined = True
            out["subtype"] = {"Personal Auto": "PPA"}.get(r.subtype, r.subtype)
        elif r.insurer == "Allstate":
            m = re.search(r"(R\d{5})", r.program)
            if m and m.group(1) in ALLSTATE_R_JOIN:
                trk, sub, disp, status = ALLSTATE_R_JOIN[m.group(1)]
                out.update(serff_tracking=trk, submitted_date=sub, disposition_date=disp,
                           disposition_status=status)
                joined = True
            elif r.subtype == "VPM/EGR":
                yr = re.search(r"(20\d{2})", r.program)
                kind = "VPM" if "VPM" in r.program else "CW"
                if yr and (kind, yr.group(1)) in ALLSTATE_VPM_JOIN:
                    trk, sub, disp = ALLSTATE_VPM_JOIN[(kind, yr.group(1))]
                    out.update(serff_tracking=trk, submitted_date=sub, disposition_date=disp,
                               disposition_status="FILED")
                    joined = True
                out["subtype"] = "PPA"
        elif r.insurer == "State Farm":
            if r.program.startswith("PV-"):
                out["filing_ref"] = r.program
                if out["disposition_status"] == "":
                    out["disposition_status"] = "FILED"
            elif r.program == "" :
                try:
                    trk, prog, sub, disp, subtype = next(sf_ph)
                    out.update(serff_tracking=trk, program=prog, filing_ref=prog,
                               submitted_date=sub, disposition_date=disp,
                               disposition_status="FILED", subtype=subtype,
                               filing_type="Rate/Rule")
                    joined = True
                except StopIteration:
                    pass
        if joined:
            out["notes"] = (str(out["notes"]) + "; tracking/dates/status joined from SERFF Filing Access summary-screen inventory").strip("; ")
        rows.append(out)
    return pd.DataFrame(rows, columns=UNIFIED_COLS), dropped

def build_ca_warff():
    ca = pd.read_csv(P2 / "ca_ledger_draft.csv", dtype=str).fillna("")
    rows = []
    for _, r in ca.iterrows():
        notes = str(r.notes)
        extra = []
        if r.eff_new_requested not in ("", "On Approval"):
            extra.append(f"requested eff new {r.eff_new_requested}")
        elif r.eff_new_requested == "On Approval":
            extra.append("requested eff: On Approval")
        if r.eff_renewal_requested not in ("", "On Approval") and r.eff_renewal_requested != r.eff_new_requested:
            extra.append(f"requested eff renewal {r.eff_renewal_requested}")
        if r.pct_indicated != "":
            extra.append(f"indicated {r.pct_indicated}%")
        if r.premium_change_usd != "":
            extra.append(f"premium change ${r.premium_change_usd}")
        if r.max_pct != "" or r.min_pct != "":
            extra.append(f"max {r.max_pct}% / min {r.min_pct}%")
        subtype = "19.0000 Personal Auto Combinations" if "19.0000" in notes else "PPA"
        rows.append(dict(
            state="CA", insurer=r.insurer.split(" Insurance Company")[0].split(" Company")[0]
                    if False else r.insurer, serff_tracking=r.serff_tracking,
            filing_ref=r.cdi_file, filing_type=r.filing_type, program=r.program,
            subtype=subtype, submitted_date=r.submitted_date,
            disposition_date=r.disposition_date, disposition_status=r.disposition_status,
            eff_new=r.eff_new_disposition, eff_renewal=r.eff_renewal_disposition,
            pct_overall=r.pct_impact, premium_usd=r.premium_usd,
            policyholders=r.policyholders, source_document=r.source_document,
            notes=("; ".join(extra + ([notes] if notes else []))).strip()))
    df = pd.DataFrame(rows, columns=UNIFIED_COLS)
    # shorten insurer names to group level for CA WARFF rows
    df["insurer"] = (df["insurer"].str.replace(" Mutual Automobile Insurance Company", "", regex=False)
                                  .str.replace(" Northbrook Indemnity Company", "", regex=False)
                                  .str.replace(" Select Insurance Company", "", regex=False)
                                  .str.replace(" Advanced Insurance Company", "", regex=False))
    df.loc[df.serff_tracking.str.startswith("SFMA"), "insurer"] = "State Farm"
    df.loc[df.serff_tracking.str.startswith("ALSE"), "insurer"] = "Allstate"
    df.loc[df.serff_tracking.str.startswith("PRGS"), "insurer"] = "Progressive"
    return df

oh_df, dropped_rows = build_oh()
ca_df = build_ca_warff()
ledger = pd.concat([oh_df, ca_df, ca_serff], ignore_index=True)
for c in ["pct_overall", "premium_usd", "policyholders"]:
    ledger[c] = pd.to_numeric(ledger[c], errors="coerce")
ledger.to_csv(P2 / "serff_ledger_full.csv", index=False)
print(f"ledger rows: {len(ledger)} (OH {len(oh_df)}, CA WARFF {len(ca_df)}, CA SERFF {len(ca_serff)}); dropped duplicates: {dropped_rows}")

# ---------------------------------------------------------------- Step 3
EVAL = pd.period_range("2020-01", "2026-10", freq="M")
EXCL_STATUS = ("Withdrawn", "Pending", "Under Review", "Under Dual Review")
PV_SUBTYPE = "19.0000 Personal Auto Combinations"

led = ledger.copy()
led["eff_new_dt"] = pd.to_datetime(led["eff_new"], errors="coerce")
led["eff_renewal_dt"] = pd.to_datetime(led["eff_renewal"], errors="coerce")
pop = led[
    ~led["disposition_status"].fillna("").str.contains("|".join(EXCL_STATUS), regex=True)
    & led["subtype"].isin(["PPA", PV_SUBTYPE])
    & led["eff_renewal_dt"].notna() & led["pct_overall"].notna()
].copy()
pop["pv_flag"] = pop["subtype"] == PV_SUBTYPE

def weight_of(r):
    if pd.notna(r.premium_usd):
        return float(r.premium_usd), "premium"
    if pd.notna(r.policyholders):
        return float(r.policyholders), "policyholders"
    return 1.0, "equal"

def monthly_series(df, date_col):
    out, meta = {}, {}
    for m in EVAL:
        sub = df[df[date_col].dt.to_period("M") == m]
        if len(sub) == 0:
            out[str(m)] = 0.0
            meta[str(m)] = dict(n=0, basis={})
            continue
        ws = [weight_of(r) for _, r in sub.iterrows()]
        w = np.array([x[0] for x in ws]); p = sub["pct_overall"].to_numpy(dtype=float)
        out[str(m)] = float(np.sum(w * p) / np.sum(w))
        basis = {}
        for _, b in ws:
            basis[b] = basis.get(b, 0) + 1
        meta[str(m)] = dict(n=int(len(sub)), basis=basis)
    return out, meta

S_main, S_meta = monthly_series(pop, "eff_renewal_dt")
S_new, _ = monthly_series(pop, "eff_new_dt")
S_ca, _ = monthly_series(pop[pop.state == "CA"], "eff_renewal_dt")
S_oh, _ = monthly_series(pop[pop.state == "OH"], "eff_renewal_dt")
s_main = pd.Series(S_main); s_main.index = pd.PeriodIndex(s_main.index, freq="M")

# fr_auto (first-release SA MoM, wave-44 reconstruction)
fa = pd.read_csv(P2 / "firstrel_auto.csv", parse_dates=["month"])
fa["per"] = fa["month"].dt.to_period("M")
fr = fa.set_index("per")["sa_mom_firstrel_series"]
fr_eval = fr.reindex(EVAL)

def pearson(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 3 or d.iloc[:, 0].std() == 0 or d.iloc[:, 1].std() == 0:
        return None, int(len(d))
    return float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]), int(len(d))

corr_a, n_a = pearson(s_main, fr_eval)

# wave-45 item-model surprise
p45 = pd.read_parquet(P2 / "pred_W45_auto_base_auto.parquet")
p45.index = pd.to_datetime(p45.index).to_period("M")
pred45 = p45["pred"].reindex(EVAL)
surp45 = fr_eval - pred45
corr_b1, n_b1 = pearson(s_main, surp45)

# avg12-naive surprise: fr minus trailing-12m mean of fr (min 6 obs, excl. current)
fr_full = fr.sort_index()
avg12 = fr_full.rolling(12, min_periods=6).mean().shift(1)
surp_avg12 = (fr_full - avg12).reindex(EVAL)
corr_b2, n_b2 = pearson(s_main, surp_avg12)

# coverage of EXP2-0027 squared residuals (OOS months of monthly_error_table)
met = pd.read_csv(P2 / "monthly_error_table.csv")
oos = met[met["in_oos78"] == True].copy()
oos["per"] = pd.PeriodIndex(oos["month"], freq="M")
total_sse = float((oos["e27"] ** 2).sum())
covered_sse = float(sum((r.e27 ** 2) for _, r in oos.iterrows()
                        if abs(s_main.get(r.per, 0.0)) > 0))
n_nonzero = int((s_main != 0).sum())

basis_totals = {}
for v in S_meta.values():
    for k, c in v["basis"].items():
        basis_totals[k] = basis_totals.get(k, 0) + c

results = dict(
    experiment="EXP2-0218",
    ledger_rows=int(len(ledger)),
    ledger_by_source=dict(oh=int(len(oh_df)), ca_warff=int(len(ca_df)), ca_serff=int(len(ca_serff))),
    dropped_oh_rows=dropped_rows,
    population_rows=int(len(pop)),
    population_pv_rows=int(pop["pv_flag"].sum()),
    population_by_state=pop["state"].value_counts().to_dict(),
    population_by_insurer=pop["insurer"].value_counts().to_dict(),
    weight_basis_filing_months=basis_totals,
    n_months_S_nonzero=n_nonzero,
    series_main_renewal=S_main, series_new=S_new, series_ca_only=S_ca, series_oh_only=S_oh,
    series_meta_main=S_meta,
    diag_a_corr_S_fr_auto=dict(corr=corr_a, n=n_a),
    diag_b_corr_S_wave45_surprise=dict(corr=corr_b1, n=n_b1),
    diag_b_corr_S_avg12_surprise=dict(corr=corr_b2, n=n_b2),
    diag_c_coverage=dict(total_sse_0027=total_sse, covered_sse=covered_sse,
                         share=(covered_sse / total_sse if total_sse else None),
                         n_oos_months=int(len(oos)), n_months_S_nonzero=n_nonzero),
)
with open(P2 / "results_p2_wave72.json", "w") as f:
    json.dump(results, f, indent=1, ensure_ascii=False, default=str)
print(json.dumps({k: results[k] for k in
      ["ledger_rows","population_rows","population_pv_rows","n_months_S_nonzero",
       "diag_a_corr_S_fr_auto","diag_b_corr_S_wave45_surprise","diag_b_corr_S_avg12_surprise",
       "diag_c_coverage","weight_basis_filing_months"]}, indent=1, default=str))
