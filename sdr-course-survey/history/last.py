LAST = {}
def L(school, course, val): LAST[(school, course)] = val
# CMU (courses.ece.cmu.edu course pages)
for c,v in [("18-059 / 18-358A4","Spring 2025"),("18-427","Fall 2025"),("18-452","Spring 2025"),("18-491","Fall 2025"),
 ("18-629D","Spring 2019"),("18-637","Spring 2020"),("18-650","Fall 2025"),("18-691","Fall 2025"),("18-723","Spring 2025"),
 ("18-727","Fall 2025"),("18-748","Spring 2021"),("18-750","Spring 2025"),("18-752","Spring 2025"),("18-754","Spring 2016"),
 ("18-758","Fall 2025"),("18-759RW","Spring 2025"),("18-792","Fall 2024"),("18-846SV","Fall 2019"),("18-848B","Fall 2026"),("18-858R1","Fall 2019")]:
    L("Carnegie Mellon",c,v)
# Illinois (Course Explorer term listings)
for c,v in [("ECE 439","Fall 2026"),("ECE 451","Spring 2025"),("ECE 453","Fall 2026"),("ECE 454","Spring 2026"),("ECE 459","Fall 2026"),
 ("ECE 461","Spring 2026"),("ECE 463","Fall 2026"),("ECE 513","Spring 2025"),("ECE 534","Fall 2026"),
 ("ECE 559","Not in 2024-2026 schedules (wireless topic last seen Fall 2012)"),("ECE 562","Fall 2024"),("ECE 563","Fall 2026")]:
    L("Illinois",c,v)
# UMD (Testudo term listings Spring 2025 - Spring 2027)
for c,v in [("ENEE 408W","Spring 2025 (scheduled again Spring 2027)"),("ENEE 420","Fall 2026"),("ENEE 425","Fall 2026"),("ENEE 426","Spring 2026 (scheduled Spring 2027)"),
 ("ENEE 428","Spring 2026 (listed as ENEE 427 from Fall 2026)"),("ENEE 489J","Not in Testudo Spring 2025-Spring 2027"),("ENEE 489L","Not in Testudo Spring 2025-Spring 2027"),
 ("ENEE 490","Not in Testudo Spring 2025-Spring 2027"),("CMSC 498X","2020-21 (per 2021 ASEE paper)"),("ENEE 620","Fall 2026"),("ENEE 621","Spring 2026 (scheduled Spring 2027)"),
 ("ENEE 623","Fall 2020"),("ENEE 625","Fall 2024"),("ENEE 626","Fall 2017"),("ENEE 627","Spring 2026 (scheduled Spring 2027)"),("ENEE 630","Fall 2026"),
 ("ENEE 634","Fall 2026 (now titled Learning and Statistical Signal Processing)"),("ENEE 720","Fall 2014"),("ENEE 723","Fall 2010")]:
    L("University of Maryland",c,v)
# MIT (EECS who-is-teaching-what, Spring 2025-Fall 2026)
NM="Not in EECS teaching lists Spring 2025-Fall 2026"
for c,v in [("6.1820","Spring 2026"),("6.2300","Spring 2026"),("6.3000","Fall 2026"),("6.3010","Spring 2026"),("6.3400",NM),("6.7000",NM),
 ("6.7020","Spring 2026"),("6.7410","Fall 2026"),("6.7411","Fall 2026"),("6.7440",NM),("6.7460",NM),("6.7470",NM),("6.7480","Fall 2025")]:
    L("MIT",c,v)
# UCSD (ECE dept tentative course lists 2023-24 .. 2026-27)
U="UC San Diego"; NU="Not on dept course lists 2023-24 through 2026-27"
for c,v in [("ECE 123","Spring 2026 (scheduled Spring 2027)"),("ECE 153","Spring 2026"),("ECE 155","Fall 2026"),("ECE 157A","Spring 2026"),("ECE 157B","Spring 2026"),
 ("ECE 159","Winter 2024"),("ECE 161A","Fall 2026"),("ECE 161B","Winter 2026"),("ECE 161C","Spring 2026"),("ECE 166","Fall 2026"),("ECE 222A","Fall 2026"),
 ("ECE 222D","Winter 2025 (scheduled Spring 2027)"),("ECE 250","Fall 2026"),("ECE 251A","Spring 2026"),("ECE 251B","Spring 2026"),("ECE 251C","Fall 2026"),
 ("ECE 251D",NU),("ECE 254",NU),("ECE 255A","Fall 2026"),("ECE 255C",NU),("ECE 257B","Winter 2026"),("ECE 257C",NU),("ECE 258A","Fall 2026"),
 ("ECE 258B","Winter 2026 (scheduled Winter 2027)"),("ECE 259A",NU),("ECE 259B",NU),("ECE 265A","Winter 2026"),("ECE 265B","Spring 2026"),("ECE 265C","Fall 2026"),
 ("ECE 265D","Winter 2026"),("ECE 275A","Winter 2025"),("ECE 275B",NU),("ECE 287","Winter 2026 (topic: Network Info Theory); MIMO & Wireless-for-ML topics planned 2026-27")]:
    L(U,c,v)
# Columbia (Directory of Classes Fall 2025, Spring 2026, Fall 2026)
C="Columbia"; NC="Not in Directory of Classes Fall 2025-Fall 2026"
for c,v in [("ELEN E3701","Spring 2026"),("ELEN E4314","Spring 2026"),("ELEN E4702","Spring 2026"),("ELEN E4703",NC),("ELEN E4815","Spring 2026"),
 ("EECS E4951",NC),("ELEN E6314",NC),("ELEN E6318","Spring 2026"),("ELEN E6712",NC),("ELEN E6713",NC),("ELEN E6717",NC),("ELEN E6718",NC),
 ("ELEN E6900",NC),("ELEN E6950",NC),("ELEN E6951",NC)]:
    L(C,c,v)
# Northwestern (dept schedule 2026-27)
N="Northwestern"; NN="Not on dept schedule for 2026-27"
for c,v in [("ELEC_ENG 307","Fall 2026"),("ELEC_ENG 308",NN),("ELEC_ENG 359","Fall 2026"),("ELEC_ENG 363","Scheduled Winter 2027"),("ELEC_ENG 378",NN+"; dept page says not currently offered"),
 ("ELEC_ENG 380","Scheduled Winter 2027"),("ELEC_ENG 395 / 495",NN),("ELEC_ENG 418","Scheduled Spring 2027"),("ELEC_ENG 422","Scheduled Winter 2027"),
 ("ELEC_ENG 426",NN),("ELEC_ENG 428","Scheduled Spring 2027"),("ELEC_ENG 463",NN),("ELEC_ENG 478","Scheduled Spring 2027")]:
    L(N,c,v)
# JHU EP (ep.jhu.edu course pages, Nov 2026)
J="Johns Hopkins"; NS="No current/upcoming sections listed"
for c,v in [("EN.525.616","Fall 2026"),("EN.525.618","Fall 2026 (next: Spring 2027)"),("EN.525.620","Fall 2026 section canceled"),("EN.525.623","Fall 2026 (next: Spring 2027)"),
 ("EN.525.627","Fall 2026"),("EN.525.630","Fall 2026"),("EN.525.631",NS),("EN.525.638","Fall 2026"),("EN.525.640","Next: Spring 2027"),("EN.525.648","Summer 2026 (no upcoming sections listed)"),
 ("EN.525.654",NS+"; last syllabus Spring 2025"),("EN.525.656","Next: Spring 2027"),("EN.525.678",NS),("EN.525.684","Fall 2026"),("EN.525.707","Next: Spring 2027"),
 ("EN.525.708","Fall 2026 section canceled"),("EN.525.718","Fall 2026"),("EN.525.721",NS+"; last syllabus Spring 2024"),("EN.525.722","Fall 2026"),("EN.525.728","Fall 2026"),
 ("EN.525.735","Next: Spring 2027"),("EN.525.736","Next: Spring 2027"),("EN.525.738","Summer 2026 (no upcoming sections listed)"),("EN.525.744","Fall 2026"),("EN.525.745",NS),
 ("EN.525.748","Fall 2026"),("EN.525.751","Fall 2026"),("EN.525.752","Next: Spring 2027 (last syllabus Spring 2024)"),("EN.525.754","No offerings shown on course page"),
 ("EN.525.761","Summer 2025 (no upcoming sections listed)"),("EN.525.768","No offerings shown on course page"),("EN.525.771","Fall 2026"),("EN.525.774","Spring 2026 section canceled; last syllabus Fall 2023"),
 ("EN.525.775","Fall 2026"),("EN.525.776","Spring 2026 (no upcoming sections listed)"),("EN.525.779","No offerings shown on course page"),("EN.525.783","Fall 2026"),
 ("EN.525.787","Fall 2026"),("EN.525.788",NS),("EN.525.789","Next: Spring 2027"),("EN.525.790","Fall 2026"),("EN.525.791",NS),("EN.525.793","Next: Spring 2027 (last syllabus Spring 2024)"),
 ("EN.605.776","No offerings shown on course page")]:
    L(J,c,v)
# Rice (courses.rice.edu schedules Spring 2025 - Fall 2026)
R="Rice"; NR="Not in Rice schedules Spring 2025-Fall 2026"
for c,v in [("ELEC 303","Fall 2026"),("ELEC 411","Fall 2025"),("ELEC 414",NR),("ELEC 430","Fall 2026"),("ELEC 431","Spring 2026"),("ELEC 514",NR),
 ("ELEC 517","Fall 2025"),("ELEC 524",NR),("ELEC 531",NR),("ELEC 533","Fall 2026"),("ELEC 535","Spring 2026"),("ELEC 538","Spring 2026"),("ELEC 551","Fall 2026"),("ELEC 558","Spring 2026")]:
    L(R,c,v)
# Georgia Tech
G="Georgia Tech"; GP="On ECE's projected grad schedule for Fall 2025-Spring 2027 (exact term not shown)"; GN="Not on ECE's projected grad schedule for Fall 2025-Spring 2027"
for c,v in [("ECE 4350","Fall 2026"),("ECE 4601","Scheduled Spring 2027"),("ECE 4606","Fall 2026"),("ECE 4607","Fall 2026"),("ECE 4863","Fall 2022"),("ECE 8803","Spring 2024"),
 ("ECE 6250","Fall 2026"),("ECE 6601","Fall 2026"),("ECE 6605","Fall 2026"),("ECE 6610","Fall 2026"),
 ("ECE 6271",GP),("ECE 6272",GP),("ECE 6360",GP),("ECE 6370",GP),("ECE 6375",GP),("ECE 6390",GP),("ECE 6420",GP),("ECE 6555",GP),("ECE 6602",GP),("ECE 6604",GP),
 ("ECE 6276",GN),("ECE 6279",GN),("ECE 6282",GN),("ECE 6361",GN),("ECE 6603",GN),("ECE 6606",GN),("ECE 6613",GN),("ECE 6615",GN),("ECE 7252",GN),
 ("DEF 4013P","Recurring professional-education short course")]:
    L(G,c,v)
# Utah (inferred from dept rotation table)
T="University of Utah"; I=" (inferred from dept rotation)"
for c,v in [("ECE 5320 / 6322","Fall 2026"+I),("ECE 5321 / 6323","Spring 2025"+I),("ECE 5324 / 6324","Spring 2026"+I),("ECE 5520","Spring 2024 (not offered Spring 2026)"+I),
 ("ECE 5525 / 6325","Spring 2025"+I),("ECE 5530 / 6530","Fall 2026"+I),("ECE 6520","Spring 2025"+I),("ECE 6521","Spring 2025 (next 2028)"+I),("ECE 6540","Spring 2026"+I),
 ("ECE 6550","Fall 2026"+I),("ECE 6590","Spring 2026"+I),("ECE 6730","Listed as N/A (not currently offered)"),("ECE 5960 / 6960","Fall 2026"+I),("ECE 5961 / 6961","Spring 2026"+I),("ECE 5510 / 6960","Fall 2026"+I)]:
    L(T,c,v)
# Arizona (dept 'Offered' column -> inferred most recent such term)
A="University of Arizona"; AF="Fall 2026 (inferred: offered every Fall)"; AS="Spring 2026 (inferred: offered every Spring)"
for c,v in [("ECE 429 / 529",AF),("ECE 435A / 535A",AS),("ECE 484 / 584",AS),("ECE 503",AF),("ECE 531",AF),("ECE 537",AF),("ECE 538",AF),("ECE 586",AF),("ECE 588",AS),
 ("ECE 635",AF),("ECE 636",AF),("ECE 638",AF),("ECE 639",AS),("ECE 678",AS)]:
    L(A,c,v)
# Misc known items
for s,c,v in [("UCLA","ECE 132A","Winter 2026"),("UCLA","ECE 230B","Spring 2026"),("UCLA","ECE 239AS","Fall 2025"),("UCLA","ECE 233","Summer 2026 (online MS section)"),
 ("Stanford","EE 379A","Winter 2026"),("Stanford","EE 379B","Spring 2026"),("Notre Dame","EE 30023 / 31023","Spring 2026"),("NC State","ECE 592","Fall 2023"),
 ("Michigan","EECS 398 / 498","Winter 2020"),("SMU","ECE 5377 / 7377","Fall 2026"),("USC","EE 535","Spring 2024"),("USC","EE 544","Spring 2020 (syllabus)"),
 ("Rutgers","16:332:546","Fall 2023 (syllabus)"),("Rutgers","14:332:421","Fall 2023 (syllabus)"),("NYU Tandon","ECE-GY 9423","Fall 2024"),
 ("Drexel","ECE 5901","New course in semester catalog (2027-28)"),("Drexel","ECE 5912","New course in semester catalog (2027-28)"),
 ("Drexel","ECE 5914","New course in semester catalog (2027-28)"),("Drexel","ECE 5930","New course in semester catalog (2027-28)"),
 ("Purdue","ECE 54400","Fall 2026 (inferred: offered each Fall)"),("Purdue","ECE 44000","Fall 2026 (inferred: offered each Fall & Spring)"),
 ("Purdue Fort Wayne","ECE 54900","Syllabus dated 2018; current offering not confirmed"),("Virginia Tech","ECE 4984","Spring 2014 (introduced); later offerings not found"),
 ("University of Maryland","CMSC 498X","2020-21 (per 2021 ASEE paper)")]:
    L(s,c,v)
