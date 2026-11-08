"""Hand-curated gold pair *specification* (inputs only).

Everything factual that can be read from a primary source is NOT typed here: assignees,
priority dates, sponsors, trial start dates, filing dates and company names are filled in by
build_links.py from the cached Google Patents / ClinicalTrials.gov / EDGAR records, and every
pair is re-checked there (drug-code regex present in the record, patent->program evidence present,
time ordering consistent with the label).

PROGRAMS: key -> (program_name, drug_codes, modality, targets(HGNC), match_regex)
  match_regex is what must appear in a trial record / SEC document for it to count as this program.

Patent->program evidence keys (checked automatically by build_links.py):
  pte:<TEXT>   a USPTO patent-term-extension legal event on the Google Patents page names the product
  ob:<NDA>     FDA Orange Book patent.txt lists the patent for that NDA
  text:<RE>    regex found in the patent description/claims (development code / antibody name)
  sec:<URL>|<RE> regex found in an SEC filing (e.g. licence statement)
"""

PROGRAMS = {
    # ---- ADCs ----
    "tdxd": ("trastuzumab deruxtecan (Enhertu)", "DS-8201;DS-8201a;T-DXd", "adc", "ERBB2",
             r"DS-?8201|trastuzumab deruxtecan|T-DXd"),
    "datodxd": ("datopotamab deruxtecan (Datroway)", "DS-1062;DS-1062a;Dato-DXd", "adc", "TACSTD2",
                r"DS-?1062|datopotamab|Dato-DXd"),
    "ev": ("enfortumab vedotin (Padcev)", "ASG-22ME;ASG-22CE;AGS-22M6E", "adc", "NECTIN4",
           r"ASG-22(ME|CE)|AGS-22M6E|enfortumab"),
    "sg": ("sacituzumab govitecan (Trodelvy)", "IMMU-132;hRS7-SN-38", "adc", "TACSTD2",
           r"IMMU-132|sacituzumab|hRS7-SN-?38"),
    "lg": ("labetuzumab govitecan", "IMMU-130;hMN14-SN38", "adc", "CEACAM5",
           r"IMMU-?130|labetuzumab|hMN-?14-SN-?38"),
    "mirv": ("mirvetuximab soravtansine (Elahere)", "IMGN853;M9346A", "adc", "FOLR1",
             r"IMGN853|mirvetuximab"),
    # ---- small molecules ----
    "soto": ("sotorasib (Lumakras)", "AMG 510", "small_molecule", "KRAS", r"AMG ?510|sotorasib"),
    "ada": ("adagrasib (Krazati)", "MRTX849", "small_molecule", "KRAS", r"MRTX-?849|adagrasib"),
    "osi": ("osimertinib (Tagrisso)", "AZD9291", "small_molecule", "EGFR", r"AZD-?9291|osimertinib"),
    "selp": ("selpercatinib (Retevmo)", "LOXO-292;LY3527723", "small_molecule", "RET",
             r"LOXO-?292|selpercatinib|LY3527723"),
    "tuca": ("tucatinib (Tukysa)", "ARRY-380;ONT-380", "small_molecule", "ERBB2",
             r"ARRY-?380|ONT-?380|tucatinib"),
    "belz": ("belzutifan (Welireg)", "PT2977;MK-6482", "small_molecule", "EPAS1",
             r"PT-?2977|MK-?6482|belzutifan"),
    # ---- antibodies / bispecifics ----
    "pembro": ("pembrolizumab (Keytruda)", "MK-3475;SCH 900475", "mab", "PDCD1",
               r"MK-?3475|pembrolizumab|SCH ?900475"),
    "nivo": ("nivolumab (Opdivo)", "MDX-1106;ONO-4538;BMS-936558", "mab", "PDCD1",
             r"MDX-?1106|ONO-?4538|BMS-?936558|nivolumab"),
    "ami": ("amivantamab (Rybrevant)", "JNJ-61186372;EM1-mAb", "bispecific", "EGFR;MET",
            r"JNJ-?61186372|amivantamab"),
    "tarla": ("tarlatamab (Imdelltra)", "AMG 757", "bispecific", "DLL3;CD3E", r"AMG ?757|tarlatamab"),
    # ---- cell therapy ----
    "tisa": ("tisagenlecleucel (Kymriah)", "CTL019;CART-19", "car_t", "CD19",
             r"CTL019|CART-?19|tisagenlecleucel"),
    "cilta": ("ciltacabtagene autoleucel (Carvykti)", "LCAR-B38M;JNJ-68284528;JNJ-4528", "car_t", "TNFRSF17",
              r"LCAR-B38M|JNJ-?68284528|JNJ-4528|ciltacabtagene|cilta-cel"),
    # ---- radioligand ----
    "psma617": ("lutetium Lu 177 vipivotide tetraxetan (Pluvicto)", "177Lu-PSMA-617;PSMA-617", "radioligand", "FOLH1",
                r"PSMA-617|PSMA617|vipivotide"),
    # ---- decoy programs used only in negatives (record side) ----
    "tdm1": ("trastuzumab emtansine (Kadcyla)", "T-DM1;trastuzumab-MCC-DM1", "adc", "ERBB2",
             r"T-DM1|trastuzumab emtansine|MCC-DM1"),
    "quiz": ("quizartinib", "AC220", "small_molecule", "FLT3", r"AC220|quizartinib"),
    "bt8009": ("zelenectide pevedotin", "BT8009", "other", "NECTIN4", r"BT8009"),
    "ags16": ("AGS-16C3F", "AGS-16C3F", "adc", "ENPP3", r"AGS-16C3F"),
    "morab202": ("farletuzumab ecteribulin", "MORAb-202", "adc", "FOLR1", r"MORAb-202|farletuzumab ecteribulin"),
    "imgn779": ("IMGN779", "IMGN779", "adc", "CD33", r"IMGN779"),
    "amg119": ("AMG 119 (DLL3 CAR-T)", "AMG 119", "car_t", "DLL3", r"AMG 119"),
    "sitra": ("sitravatinib", "MGCD516", "small_molecule", "AXL;MET", r"MGCD516|sitravatinib"),
    "roci": ("rociletinib", "CO-1686", "small_molecule", "EGFR", r"CO-1686|rociletinib"),
    "gefi": ("gefitinib (Iressa)", "ZD1839", "small_molecule", "EGFR", r"ZD ?1839|gefitinib"),
    "laz": ("lazertinib", "YH25448;JNJ-73841937", "small_molecule", "EGFR", r"YH25448|lazertinib"),
    "prals": ("pralsetinib", "BLU-667", "small_molecule", "RET", r"BLU-667|pralsetinib"),
    "cemi": ("cemiplimab (Libtayo)", "REGN2810", "mab", "PDCD1", r"REGN2810|cemiplimab"),
    "adavo": ("adavosertib", "MK-1775;AZD1775", "small_molecule", "WEE1", r"MK-?1775|adavosertib"),
    "dasa": ("dasatinib (Sprycel)", "BMS-354825", "small_molecule", "ABL1", r"BMS-354825|dasatinib"),
    "talq": ("talquetamab", "JNJ-64407564", "bispecific", "GPRC5D;CD3E", r"talquetamab|JNJ-64407564"),
    "tec": ("teclistamab", "JNJ-64007957", "bispecific", "TNFRSF17;CD3E", r"teclistamab|JNJ-64007957"),
    "axicel": ("axicabtagene ciloleucel (Yescarta)", "KTE-C19", "car_t", "CD19", r"axicabtagene|KTE-C19"),
    "cartpsma": ("CART-PSMA-TGFbetaRDN", "CART-PSMA-TGFbRDN", "car_t", "FOLH1", r"CART-PSMA"),
    "idecel": ("idecabtagene vicleucel (Abecma)", "bb2121", "car_t", "TNFRSF17", r"bb2121|idecabtagene"),
    "pnt2002": ("177Lu-PNT2002 (PSMA I&T)", "PNT2002;177Lu-PSMA-I&T", "radioligand", "FOLH1", r"PNT2002|PSMA-I&T"),
    "lutathera": ("lutetium Lu 177 dotatate (Lutathera)", "177Lu-DOTA0-Tyr3-Octreotate", "radioligand", "SSTR2",
                  r"177Lu-DOTA0-Tyr3-Octreotate|Lutathera"),
}

# SEC documents (url -> EFTS query used to retrieve filing metadata)
SEC = {
    "sg_immu_10k_2013": ("https://www.sec.gov/Archives/edgar/data/722830/000119312513343873/d566443d10k.htm", '"IMMU-132"', "10-K"),
    "mirv_imgn_10k_2011": ("https://www.sec.gov/Archives/edgar/data/855654/000104746911007714/a2205398z10-k.htm", '"IMGN853"', "10-K"),
    "ada_mrtx_10k_2019": ("https://www.sec.gov/Archives/edgar/data/1576263/000162828019002289/mrtx-20181231x10k.htm", '"MRTX849"', "10-K"),
    "soto_amgn_10k_2019": ("https://www.sec.gov/Archives/edgar/data/318154/000031815419000008/amgn-12312018x10kq42018.htm", '"AMG 510"', "10-K"),
    "selp_loxo_10k_2017": ("https://www.sec.gov/Archives/edgar/data/1581720/000110465917014836/a17-1074_110k.htm", '"LOXO-292"', "10-K"),
    "selp_arry_10k_2017": ("https://www.sec.gov/Archives/edgar/data/1100412/000162828017008555/a06301710-k.htm", '"LOXO-292"', "10-K"),
    "belz_peloton_s1_2019": ("https://www.sec.gov/Archives/edgar/data/1525145/000119312519122479/d693812ds1.htm", '"PT2977"', "S-1"),
    "psma_ecyt_10k_2018": ("https://www.sec.gov/Archives/edgar/data/1235007/000155837018001164/ecyt-20171231x10k.htm", '"PSMA-617"', "10-K"),
    "ev_sgen_10k_2012": ("https://www.sec.gov/Archives/edgar/data/1060736/000119312512088821/d258205d10k.htm", '"ASG-22ME"', "10-K"),
    "tuca_onty_10k_2014": ("https://www.sec.gov/Archives/edgar/data/1412067/000119312514097925/d654924d10k.htm", '"ONT-380"', "10-K"),
    "cilta_legn_f1_2020": ("https://www.sec.gov/Archives/edgar/data/1801198/000119312520141663/d884493df1.htm", '"LCAR-B38M"', "F-1"),
    "tisa_nvs_20f_2013": ("https://www.sec.gov/Archives/edgar/data/1114448/000104746913000377/a2212460z20-f.htm", '"CTL019"', "20-F"),
    # competitor filings that merely mention the program (negatives)
    "neg_synta_10k_2015": ("https://www.sec.gov/Archives/edgar/data/1157601/000104746915002022/a2223524z10-k.htm", '"IMMU-132"', "10-K"),
    "neg_ecyt_10k_2013": ("https://www.sec.gov/Archives/edgar/data/1235007/000114420413015715/v336044_10k.htm", '"IMGN853"', "10-K"),
    "neg_rvmd_10k_2020": ("https://www.sec.gov/Archives/edgar/data/1628171/000156459020014169/rvmd-10k_20191231.htm", '"AMG 510"', "10-K"),
    "neg_tptx_10k_2020": ("https://www.sec.gov/Archives/edgar/data/1595893/000156459020011492/tptx-10k_20191231.htm", '"LOXO-292"', "10-K"),
}

# Patent -> program evidence (positives); also defines the gold patent for each program.
PATENTS = {
    "tdxd": ("US9808537B2", ["pte:ENHERTU"]),
    "datodxd": ("US10227417B2", [r"claims:anti-TROP2 antibody", r"text:TINA1"]),
    "ev": ("US8637642B2", ["pte:PADCEV"]),
    "sg": ("US7999083B2", ["pte:TRODELVY", r"claims:hRS7"]),
    "lg": ("US7999083B2", [r"claims:hMN-14", r"text:hMN-14-\[?CL2A-SN-38|hMN-14-CL2A"]),
    "mirv": ("US8557966B2", [r"claims:folate receptor 1", r"text:huMov19"]),
    "soto": ("US10519146B2", ["ob:214665"]),
    "ada": ("US10689377B2", ["ob:216340"]),
    "osi": ("US8946235B2", ["ob:208065"]),
    "selp": ("US10112942B2", ["ob:213246"]),
    "tuca": ("US8648087B2", ["ob:213411"]),
    "belz": ("US9908845B2", ["ob:215383"]),
    "pembro": ("US8354509B2", ["pte:KEYTRUDA"]),
    "nivo": ("US8008449B2", ["pte:OPDIVO"]),
    "ami": ("US9593164B2", [r"text:EM1-mAb", r"claims:EGFR\)/hepatocyte growth factor receptor \(c-Met\)"]),
    "tisa": ("US8911993B2", [r"claims:CD19 antigen binding domain.*4-1BB",
                              "sec:https://www.sec.gov/Archives/edgar/data/1114448/000104746913000377/a2212460z20-f.htm|CTL019.{0,200}licensed from University of Pennsylvania"]),
    "cilta": ("US10934363B2", [r"claims:BCMA.*V ?H ?H",
                                "sec:https://www.sec.gov/Archives/edgar/data/1801198/000180119823000019/legn-20221231.htm|PCT application filed in August 2016 .{0,80}relating to the cilta-cel"]),
    "psma617": ("US10398791B2", ["ob:215833"]),
}

# (label, program_key_of_patent, record_program_key, source, record_ref, relation/neg_type, rationale)
#   record_ref: NCT id for ctgov, SEC key for sec.
#   relation (positives): self | subsidiary | acquired | licensee  (sponsor vs assignee)
#   neg_type (negatives): same_target_diff_sponsor | same_sponsor_diff_program | similar_modality_diff_target
#                         | before_priority | competitor_mention | same_target_diff_modality
PAIRS = [
    # ===================== POSITIVES =====================
    (1, "tdxd", "tdxd", "ctgov", "NCT02564900", "self", "First-in-human DS-8201a study by the assignee."),
    (1, "tdxd", "tdxd", "ctgov", "NCT03248492", "self", "DESTINY-Breast01; Daiichi Sankyo sponsor, AstraZeneca co-development partner (2019) as collaborator."),
    (1, "datodxd", "datodxd", "ctgov", "NCT03401385", "self", "TROPION-PanTumor01 FIH of DS-1062a; assignee Daiichi Sankyo (co-assignee Sapporo Medical University, antibody origin)."),
    (1, "ev", "ev", "ctgov", "NCT01409135", "subsidiary", "FIH of AGS-22M6E/ASG-22CE; sponsor Astellas = parent of assignee Agensys; co-assignee Seattle Genetics listed as collaborator."),
    (1, "ev", "ev", "ctgov", "NCT02091999", "subsidiary", "EV-101 dose escalation; Astellas (Agensys parent) with Seagen collaborator."),
    (1, "ev", "ev", "sec", "ev_sgen_10k_2012", "self", "Seattle Genetics (co-assignee) 10-K describing ASG-22ME clinical ADC program with Agensys/Astellas."),
    (1, "sg", "sg", "ctgov", "NCT01631552", "acquired", "IMMU-132 phase 1/2 begun by Immunomedics; record now shows Gilead (acquired Immunomedics 2020). Priority 2002 -> trial ~10 y later (outside a 5-y window)."),
    (1, "sg", "sg", "sec", "sg_immu_10k_2013", "self", "Immunomedics 10-K describing hRS7-SN-38 (IMMU-132) program."),
    (1, "lg", "lg", "ctgov", "NCT01270698", "acquired", "Same platform patent also claims hMN-14-CL2A-SN-38 (labetuzumab govitecan, IMMU-130): one patent -> several programs. Sponsor shown as Gilead (acquirer of Immunomedics)."),
    (1, "mirv", "mirv", "ctgov", "NCT01609556", "self", "FIH of mirvetuximab soravtansine by ImmunoGen (acquired by AbbVie 2024)."),
    (1, "mirv", "mirv", "sec", "mirv_imgn_10k_2011", "self", "ImmunoGen 10-K (FY2011) listing IMGN853 for FOLR1-expressing cancers, pre-IND."),
    (1, "soto", "soto", "ctgov", "NCT03600883", "self", "CodeBreaK 100 FIH of AMG 510 by Amgen."),
    (1, "soto", "soto", "sec", "soto_amgn_10k_2019", "self", "Amgen FY2018 10-K pipeline table lists AMG 510."),
    (1, "ada", "ada", "ctgov", "NCT03785249", "self", "KRYSTAL-1 FIH of MRTX849 by Mirati (co-assignee with Array BioPharma; Mirati acquired by BMS 2024)."),
    (1, "ada", "ada", "sec", "ada_mrtx_10k_2019", "self", "Mirati FY2018 10-K describing MRTX849 KRAS G12C program."),
    (1, "osi", "osi", "ctgov", "NCT01802632", "self", "AURA FIH of AZD9291 by AstraZeneca."),
    (1, "osi", "osi", "ctgov", "NCT02094261", "self", "AURA2 phase 2 of AZD9291 by AstraZeneca."),
    (1, "selp", "selp", "ctgov", "NCT03157128", "licensee", "LIBRETTO-001 of LOXO-292; patent assigned to Array BioPharma, compound developed by Loxo Oncology under the Array-Loxo collaboration; record now lists Eli Lilly (acquired Loxo 2019)."),
    (1, "selp", "selp", "sec", "selp_loxo_10k_2017", "licensee", "Loxo Oncology FY2016 10-K describing LOXO-292 (RET); Loxo = licensee/collaborator of assignee Array."),
    (1, "selp", "selp", "sec", "selp_arry_10k_2017", "self", "Array BioPharma (assignee) FY2017 10-K mentions LOXO-292 from its Loxo collaboration."),
    (1, "belz", "belz", "ctgov", "NCT02974738", "self", "Phase 1 of PT2977 by Peloton (assignee; acquired by Merck 2019 - record sponsor 'Peloton ..., a subsidiary of Merck')."),
    (1, "belz", "belz", "sec", "belz_peloton_s1_2019", "self", "Peloton S-1 (2019) describing PT2977."),
    (1, "pembro", "pembro", "ctgov", "NCT01295827", "subsidiary", "KEYNOTE-001; patent assigned to MSD Oss B.V. (ex-Organon, via Schering-Plough -> Merck 2009); sponsor Merck Sharp & Dohme."),
    (1, "pembro", "pembro", "ctgov", "NCT01704287", "subsidiary", "KEYNOTE-002; Merck Sharp & Dohme sponsor, assignee is Merck's Dutch subsidiary."),
    (1, "nivo", "nivo", "ctgov", "NCT00441337", "acquired", "First MDX-1106 trial; co-assignees Medarex (acquired by BMS 2009) and Ono; record now lists BMS."),
    (1, "nivo", "nivo", "ctgov", "NCT00730639", "acquired", "BMS-936558 phase 1 by BMS with Ono collaborator."),
    (1, "nivo", "nivo", "ctgov", "NCT00836888", "self", "ONO-4538 Japanese phase 1 by co-assignee Ono."),
    (1, "ami", "ami", "ctgov", "NCT02609776", "self", "CHRYSALIS FIH of JNJ-61186372 by Janssen R&D (assignee Janssen Biotech, same J&J group)."),
    (1, "ami", "ami", "ctgov", "NCT04077463", "self", "CHRYSALIS-2: lazertinib +/- amivantamab (JNJ-61186372) by Janssen R&D; combination trial still counts for the amivantamab program."),
    (1, "tisa", "tisa", "ctgov", "NCT01626495", "self", "UPenn phase I/IIa CART19 after priority date; assignee UPenn (licensed to Novartis 2012)."),
    (1, "tisa", "tisa", "ctgov", "NCT02435849", "licensee", "ELIANA (CTL019) sponsored by Novartis, licensee of UPenn patent rights."),
    (1, "tisa", "tisa", "sec", "tisa_nvs_20f_2013", "licensee", "Novartis 20-F (2012) pipeline: CTL019 'licensed from University of Pennsylvania'."),
    (1, "cilta", "cilta", "ctgov", "NCT03090659", "subsidiary", "LEGEND-2 of LCAR-B38M by Nanjing Legend (parent group of assignee Legend Biotech USA)."),
    (1, "cilta", "cilta", "ctgov", "NCT03548207", "licensee", "CARTITUDE-1 of JNJ-68284528 sponsored by Janssen (Legend's 2017 collaboration/licence partner)."),
    (1, "cilta", "cilta", "sec", "cilta_legn_f1_2020", "subsidiary", "Legend Biotech Corp F-1 (2020) describing LCAR-B38M/JNJ-4528."),
    (1, "psma617", "psma617", "ctgov", "NCT03042312", "licensee", "Endocyte-sponsored 177Lu-PSMA-617 trial; patent assigned to DKFZ + Univ. Heidelberg, licensed via ABX to Endocyte (2017), Endocyte acquired by Novartis 2018."),
    (1, "psma617", "psma617", "ctgov", "NCT03392428", "licensee", "TheraP: academic sponsor (ANZUP) with Endocyte as collaborator - sponsor != assignee, link only via collaborator/drug code."),
    (1, "psma617", "psma617", "sec", "psma_ecyt_10k_2018", "licensee", "Endocyte FY2017 10-K describing 177Lu-PSMA-617 and the ABX licence."),

    # ===================== NEGATIVES =====================
    (0, "tdxd", "tdm1", "ctgov", "NCT01772472", "same_target_diff_sponsor", "KATHERINE: T-DM1 (Roche/Genentech) - same target (HER2) and modality (ADC), different program and sponsor."),
    (0, "tdxd", "quiz", "ctgov", "NCT02039726", "same_sponsor_diff_program", "QuANTUM-R: quizartinib (FLT3 small molecule) - same sponsor Daiichi Sankyo, unrelated program."),
    (0, "datodxd", "sg", "ctgov", "NCT01631552", "same_target_diff_sponsor", "IMMU-132 (TROP2 ADC, Immunomedics/Gilead): same target & modality, different sponsor; trial also starts before the Dato-DXd priority date."),
    (0, "datodxd", "tdxd", "ctgov", "NCT02564900", "same_sponsor_diff_program", "DS-8201a FIH: same assignee, same DXd linker-payload platform, but HER2 not TROP2; the TROP2 patent claims only anti-TROP2 conjugates."),
    (0, "ev", "bt8009", "ctgov", "NCT04561362", "same_target_diff_sponsor", "BT8009 (Bicycle toxin conjugate vs Nectin-4): same target, different sponsor and modality."),
    (0, "ev", "ags16", "ctgov", "NCT01672775", "same_sponsor_diff_program", "AGS-16C3F (ENPP3 ADC) by Agensys: same assignee and modality, different target."),
    (0, "sg", "datodxd", "ctgov", "NCT03401385", "same_target_diff_sponsor", "Dato-DXd (TROP2 ADC, Daiichi Sankyo): same target & modality, different sponsor/payload."),
    (0, "sg", "sg", "sec", "neg_synta_10k_2015", "competitor_mention", "Synta Pharmaceuticals 10-K lists IMMU-132 as a competing SN-38 conjugate: drug code matches but filer is unaffiliated (not a development signal of the assignee)."),
    (0, "mirv", "morab202", "ctgov", "NCT03386942", "same_target_diff_sponsor", "MORAb-202 (FRalpha ADC, Eisai): same target & modality, different sponsor."),
    (0, "mirv", "imgn779", "ctgov", "NCT02674763", "same_sponsor_diff_program", "IMGN779 (CD33 ADC) by ImmunoGen: same sponsor & modality, different target."),
    (0, "mirv", "mirv", "sec", "neg_ecyt_10k_2013", "competitor_mention", "Endocyte 10-K mentions ImmunoGen's IMGN853 as competition: drug-code hit in an unaffiliated filer's document."),
    (0, "soto", "ada", "ctgov", "NCT03785249", "same_target_diff_sponsor", "MRTX849 (KRAS G12C, Mirati) vs Amgen sotorasib patent: same target & modality, different sponsor."),
    (0, "soto", "amg119", "ctgov", "NCT03392064", "same_sponsor_diff_program", "AMG 119 (DLL3 CAR-T) by Amgen: same sponsor, different target and modality."),
    (0, "soto", "soto", "sec", "neg_rvmd_10k_2020", "competitor_mention", "Revolution Medicines 10-K mentions Amgen's AMG 510 (combination collaboration): filer is not the assignee or an affiliate."),
    (0, "ada", "soto", "ctgov", "NCT03600883", "same_target_diff_sponsor", "AMG 510 (KRAS G12C, Amgen) vs Mirati/Array adagrasib patent."),
    (0, "ada", "sitra", "ctgov", "NCT02219711", "same_sponsor_diff_program", "Sitravatinib (multi-kinase inhibitor) by Mirati: same sponsor & modality, different targets."),
    (0, "osi", "roci", "ctgov", "NCT01526928", "same_target_diff_sponsor", "Rociletinib (EGFR T790M, Clovis): same target & modality, different sponsor."),
    (0, "osi", "gefi", "ctgov", "NCT00006048", "before_priority", "Gefitinib (AstraZeneca, EGFR) phase 3 from 2000: same sponsor & target, different program, and starts years before the osimertinib priority date."),
    (0, "osi", "laz", "ctgov", "NCT03046992", "same_target_diff_sponsor", "Lazertinib (YH25448, Yuhan): third-generation EGFR TKI from a different sponsor."),
    (0, "selp", "prals", "ctgov", "NCT03037385", "same_target_diff_sponsor", "ARROW: pralsetinib (BLU-667; Blueprint, record now Roche) - same target RET, different sponsor."),
    (0, "selp", "selp", "sec", "neg_tptx_10k_2020", "competitor_mention", "Turning Point Therapeutics 10-K cites LOXO-292 as a competitor RET inhibitor: unaffiliated filer."),
    (0, "pembro", "nivo", "ctgov", "NCT00730639", "same_target_diff_sponsor", "Nivolumab (BMS) PD-1 mAb vs pembrolizumab patent: same target & modality, different sponsor."),
    (0, "pembro", "cemi", "ctgov", "NCT02383212", "same_target_diff_sponsor", "Cemiplimab (Regeneron) PD-1 mAb: same target & modality, different sponsor."),
    (0, "pembro", "belz", "ctgov", "NCT02974738", "same_sponsor_diff_program", "Belzutifan (Peloton, a Merck subsidiary): affiliated sponsor, different target & modality."),
    (0, "pembro", "adavo", "ctgov", "NCT01357161", "same_sponsor_diff_program", "Adavosertib (MK-1775, WEE1) by Merck Sharp & Dohme: same sponsor, different program."),
    (0, "nivo", "pembro", "ctgov", "NCT01295827", "same_target_diff_sponsor", "KEYNOTE-001 pembrolizumab (Merck) vs Medarex/Ono nivolumab patent."),
    (0, "nivo", "cemi", "ctgov", "NCT02383212", "same_target_diff_sponsor", "Cemiplimab (Regeneron) vs nivolumab patent."),
    (0, "nivo", "dasa", "ctgov", "NCT00101816", "before_priority", "Dasatinib (BMS) trial: affiliated sponsor (BMS acquired Medarex), different program, and starts before the nivolumab priority date."),
    (0, "ami", "laz", "ctgov", "NCT03046992", "same_target_diff_modality", "Lazertinib monotherapy (Yuhan; later licensed to Janssen 2018) - EGFR small molecule, not the bispecific."),
    (0, "ami", "osi", "ctgov", "NCT01802632", "same_target_diff_modality", "Osimertinib (AstraZeneca) EGFR small molecule vs Janssen EGFR/MET bispecific patent."),
    (0, "ami", "talq", "ctgov", "NCT03399799", "same_sponsor_diff_program", "Talquetamab (GPRC5DxCD3 bispecific) by Janssen: same sponsor & modality, different targets."),
    (0, "tisa", "tisa", "ctgov", "NCT01029366", "before_priority", "UPenn CART-19 pilot of the same CAR started 2010-03, before the 2010-12-09 priority date: right program, but excluded by the after-priority rule."),
    (0, "tisa", "axicel", "ctgov", "NCT02348216", "same_target_diff_sponsor", "ZUMA-1 axicabtagene ciloleucel (Kite/Gilead): CD19 CAR-T from a different sponsor."),
    (0, "tisa", "cartpsma", "ctgov", "NCT03089203", "same_sponsor_diff_program", "UPenn CART-PSMA: same assignee & modality, different target."),
    (0, "cilta", "idecel", "ctgov", "NCT02658929", "same_target_diff_sponsor", "bb2121 ide-cel (Celgene/bluebird): BCMA CAR-T from a different sponsor."),
    (0, "cilta", "tec", "ctgov", "NCT03145181", "same_target_diff_modality", "Teclistamab (BCMAxCD3 bispecific) by Janssen: licensee sponsor and same target, but different modality/program."),
    (0, "psma617", "pnt2002", "ctgov", "NCT04647526", "same_target_diff_sponsor", "SPLASH: 177Lu-PNT2002 (PSMA I&T; POINT/Lilly) - same target & modality, different molecule and sponsor."),
    (0, "psma617", "lutathera", "ctgov", "NCT01578239", "before_priority", "NETTER-1 Lutathera (AAA, Novartis subsidiary since 2018): radioligand, different target (SSTR2), started before priority."),
    (0, "psma617", "cartpsma", "ctgov", "NCT03089203", "same_target_diff_modality", "CART-PSMA (UPenn): same target, CAR-T instead of radioligand, unrelated sponsor."),
]


# Pairs prepared but NOT included because the tucatinib patent page (US8648087B2, listed in the
# Orange Book for NDA 213411) could not be fetched from Google Patents during curation (HTTP 503
# rate limiting).  Append these to PAIRS and rerun build_links.py + gp_fetch.py build once the page
# is cached; check the priority date against the 2008 ARRY-380 trial first.
PENDING_PAIRS = [
    (1, "tuca", "tuca", "ctgov", "NCT02025192", "licensee", "Phase 1b of ONT-380 run by Oncothyreon/Cascadian (Array licensee; Cascadian acquired by Seattle Genetics 2018, record now shows Seagen)."),
    (1, "tuca", "tuca", "sec", "tuca_onty_10k_2014", "licensee", "Oncothyreon FY2013 10-K: collaborating with Array to develop ONT-380."),
    (0, "tuca", "tdxd", "ctgov", "NCT02564900", "same_target_diff_modality", "DS-8201a (HER2 ADC, Daiichi Sankyo) vs Array's HER2 TKI patent: same target, different modality and sponsor."),
    (0, "tuca", "tdm1", "ctgov", "NCT00509769", "same_target_diff_modality", "T-DM1 (Genentech, HER2 ADC) vs tucatinib patent: same target, different modality/sponsor."),
]
