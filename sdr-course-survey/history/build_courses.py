import csv

SDR = "SDR & hands-on radio"
WC = "Wireless & communication systems"
CT = "Comm theory, info theory & coding"
RF = "RF, microwave & antennas"
RAD = "Radar & EW"
SP = "Signal processing & estimation"
NET = "Wireless networks"

UG, GR, BOTH = "Undergrad", "Grad", "UG/Grad"

rows = []  # (school, course, title, cat, level, notes, source)

def add(school, src, items):
    for it in items:
        course, title, cat, level = it[:4]
        notes = it[4] if len(it) > 4 else ""
        s = it[5] if len(it) > 5 else src
        rows.append((school, course, title, cat, level, notes, s))

# ---------------- Arizona State ----------------
asu_g = "https://ecee.engineering.asu.edu/course-prerequisites-and-topics/"
asu_u = "https://ecee.engineering.asu.edu/students/undergraduate/course-syllabi"
add("Arizona State", asu_g, [
    ("EEE 404", "Real-Time DSP Systems", SP, UG, "", asu_u),
    ("EEE 407", "Digital Signal Processing", SP, UG, "", asu_u),
    ("EEE 443", "Antennas for Wireless Communications", RF, UG, "", asu_u),
    ("EEE 445", "Microwaves", RF, UG, "", asu_u),
    ("EEE 455", "Communication Systems", WC, UG, "", asu_u),
    ("EEE 459", "Communication Networks", NET, UG, "", asu_u),
    ("EEE 498", "Introduction to RF and Wireless Radio Design", RF, UG, "Special-topics offering", asu_u),
    ("EEE 505", "Time-Frequency Signal Processing", SP, GR),
    ("EEE 506", "Digital Spectral Analysis", SP, GR),
    ("EEE 509", "DSP Algorithms and Software", SP, GR),
    ("EEE 522", "Radio Frequency Test", RF, GR),
    ("EEE 524", "Communication Transceiver Circuits Design", RF, GR),
    ("EEE 543", "Antenna Analysis and Design", RF, GR),
    ("EEE 544", "High-Resolution Radar", RAD, GR),
    ("EEE 545", "Microwave Circuit Design", RF, GR),
    ("EEE 547", "Microwave Solid-State Circuit Design I", RF, GR),
    ("EEE 551", "Information Theory", CT, GR),
    ("EEE 552", "Digital and Wireless Communications", WC, GR),
    ("EEE 553", "Error Control Coding", CT, GR),
    ("EEE 554", "Probability and Random Processes", SP, GR),
    ("EEE 556", "Detection and Estimation Theory", SP, GR),
    ("EEE 557", "Broadband Networks", NET, GR),
    ("EEE 558", "Recent Advances in Communications", WC, GR),
    ("EEE 559", "Wireless Networks", NET, GR),
    ("EEE 581", "Filtering of Stochastic Processes", SP, GR),
    ("EEE 596", "Adaptive Signal Processing", SP, GR),
])

# ---------------- Carnegie Mellon ----------------
cmu = "https://courses.ece.cmu.edu/"
add("Carnegie Mellon", cmu, [
    ("18-059 / 18-358A4", "Introduction to Amateur Radio", SDR, UG, "Mini/special-topics course"),
    ("18-427", "Board-Level RF Systems for the Internet-of-Things", RF, UG),
    ("18-452", "Wireless Networking and Applications", NET, UG),
    ("18-491", "Digital Signal Processing", SP, UG),
    ("18-629D", "Special Topics in Circuits: IC Design for Wireless Communication Systems", RF, GR),
    ("18-637", "Wireless Security", NET, GR),
    ("18-650", "Policies of Wireless Systems", WC, GR, "Spectrum/telecom policy"),
    ("18-691", "Digital Signal Processing", SP, GR),
    ("18-723", "RFIC Design and Implementation", RF, GR),
    ("18-727", "Board-Level RF Systems for the Internet-of-Things", RF, GR),
    ("18-748", "Wireless Sensor Networks", NET, GR),
    ("18-750", "Wireless Networks and Applications", NET, GR),
    ("18-752", "Estimation, Detection and Learning", SP, GR),
    ("18-754", "Error Control Coding", CT, GR),
    ("18-758", "Wireless Communications", WC, GR, "Offered every fall", "https://courses.ece.cmu.edu/18758"),
    ("18-759RW", "Wireless Communications and Mobile Networks", WC, GR, "CMU-Africa (Rwanda) campus", "https://courses.ece.cmu.edu/18759RW"),
    ("18-792", "Advanced Digital Signal Processing", SP, GR),
    ("18-846SV", "Wireless Systems Design Experience", WC, GR, "Silicon Valley campus"),
    ("18-848B", "Special Topics in Embedded Systems: Machine Learning for Radar", RAD, GR),
    ("18-858R1", "Special Topics in Communications: Wireless Systems Lab", SDR, GR, "CMU-Africa (Rwanda) campus; last listed 2019", "https://courses.ece.cmu.edu/18858R1"),
])

# ---------------- Cleveland State ----------------
csu = "https://engineering.csuohio.edu/ece/intelligent-wireless-and-communications-networking-research"
add("Cleveland State", csu, [
    ("EEC 430", "Digital Signal Processing", SP, UG),
    ("EEC 450", "Communications", WC, UG),
    ("EEC 451", "Communications Lab", WC, UG),
    ("EEC 456", "Software Defined Radio", SDR, UG, "Cross-listed with EEC 556", "https://eecs.csuohio.edu/~rahmati/eec456-eec556.html"),
    ("EEC 457", "Modern Applications of Digital Communications", WC, UG),
    ("EEC 530", "Digital Signal Processing", SP, GR),
    ("EEC 556", "Software Defined Radio", SDR, GR, "Cross-listed with EEC 456", "https://eecs.csuohio.edu/~rahmati/eec456-eec556.html"),
    ("EEC 557", "Modern Applications of Digital Communications", WC, GR),
    ("EEC 650", "Signal Detection and Estimation", SP, GR),
    ("EEC 651", "Digital Communications", CT, GR),
    ("EEC 652", "Error Control Coding", CT, GR),
    ("EEC 653", "Information Theory", CT, GR),
    ("EEC 654", "Mobile Communications", WC, GR),
    ("EEC 655", "Satellite Communications", WC, GR),
])

# ---------------- Columbia ----------------
col = "https://www.ee.columbia.edu/sites/default/files/content/Communications Flowchart 2021 Fall.pdf"
colc = "https://www.ee.columbia.edu/sites/default/files/content/docs/Integrated_Circuits_and_Systems_And_Electronics_2026.pdf"
add("Columbia", col, [
    ("ELEN E3701", "Introduction to Communication Systems", WC, UG),
    ("ELEN E4314", "Communication Circuits", RF, BOTH, "", colc),
    ("ELEN E4702", "Digital Communications", CT, BOTH),
    ("ELEN E4703", "Wireless Communications", WC, BOTH),
    ("ELEN E4815", "Random Signals and Noise", SP, BOTH),
    ("EECS E4951", "Wireless Networks and Systems", NET, BOTH),
    ("ELEN E6314", "Advanced Communication Circuits", RF, GR, "", colc),
    ("ELEN E6318", "Microwave Circuit Design", RF, GR, "", colc),
    ("ELEN E6712", "Communication Theory", CT, GR),
    ("ELEN E6713", "Topics in Communications", WC, GR, "Rotating topics, e.g. mmWave & Applications for 5G, Wireless Sensing, Modern Digital Modulation"),
    ("ELEN E6717", "Information Theory", CT, GR),
    ("ELEN E6718", "Error Correcting Codes", CT, GR),
    ("ELEN E6900", "Topics: Advanced Topics in Wireless Communications & Networking", WC, GR, "Topics course; past offering"),
    ("ELEN E6950", "Wireless and Mobile Networking I", NET, GR),
    ("ELEN E6951", "Wireless and Mobile Networking II", NET, GR, "", "https://www.ee.columbia.edu/ms-concentrations"),
])

# ---------------- Drexel ----------------
dx = "https://research.coe.drexel.edu/ece/dwsl/education-and-outreach/"
dxew = "https://catalog.drexel.edu/2027-2028/graduate/engineering/pbc-electronic-warfare/"
dxf = "https://drexel.edu/engineering/academics/departments/electrical-computer-engineering/resources/current-grad/course-foundations"
add("Drexel", dx, [
    ("ECES 306", "Analog and Digital Communications", WC, UG),
    ("ECES 352", "Introduction to Digital Signal Processing", SP, UG, "", dxf),
    ("ECES 354", "Wireless, Mobile & Cellular Communications", WC, UG, "", dxf),
    ("ECEE 354", "Wireless and Optical Electronics", RF, UG, "", dxf),
    ("ECE 430", "Software Defined Radio Lab", SDR, UG),
    ("ECE 630", "Software Defined Radio Laboratory", SDR, GR, "", "https://catalog.drexel.edu/search/?P=ECE+630"),
    ("ECE T512", "Special Topics: Wireless Systems", WC, GR),
    ("ECE T690", "Special Topics: Wireless Network Security Lab", SDR, GR, "Uses Drexel Grid SDR testbed"),
    ("ECE 5901", "Introduction to Radar", RAD, GR, "New semester-system number (2027-28 catalog, Electronic Warfare certificate)", dxew),
    ("ECE 5912", "Wireless Communications", WC, GR, "New semester-system number (2027-28 catalog)", dxew),
    ("ECE 5914", "Basic Electronic Warfare Concepts", RAD, GR, "New semester-system number (2027-28 catalog)", dxew),
    ("ECE 5930", "Software-Defined Radio", SDR, GR, "New semester-system number (2027-28 catalog)", dxew),
])

# ---------------- Georgia Tech ----------------
gtu = "https://catalog.gatech.edu/colleges/coe/electrical-computer-engineering"
gtg = "https://catalog.gatech.edu/courses-grad/ece"
add("Georgia Tech", gtu, [
    ("ECE 4260", "Random Signals and Applications", SP, UG),
    ("ECE 4270", "Fundamentals of Digital Signal Processing", SP, UG),
    ("ECE 4271", "Applications of Digital Signal Processing", SP, UG),
    ("ECE 4350", "Electromagnetic and Microwave Applications", RF, UG),
    ("ECE 4370", "Antenna Engineering", RF, UG),
    ("ECE 4371", "Antenna Engineering Laboratory", RF, UG),
    ("ECE 4390", "Introduction to Radar and Electromagnetic Sensing", RAD, UG),
    ("ECE 4415", "RF Engineering I", RF, UG),
    ("ECE 4418", "RF Engineering II", RF, UG),
    ("ECE 4601", "Communication Systems", WC, UG),
    ("ECE 4606", "Wireless Communications", WC, UG),
    ("ECE 4607", "Mobile and Wireless Networks", NET, UG),
    ("ECE 4612", "Telecommunications Systems Laboratory", WC, UG),
    ("ECE 4863", "Special Topics: Software Defined Radios", SDR, UG, "Special topics (GNU Radio + ADALM-Pluto); offered Fall 2022", "https://specialtopics.ece.gatech.edu/files/2022/04/2022Fall-4863-Syllabus-SoftwareDefinedRadios-v1.pdf"),
    ("ECE 6250", "Advanced Digital Signal Processing", SP, GR, "", gtg),
    ("ECE 6271", "Adaptive Filtering", SP, GR, "", gtg),
    ("ECE 6272", "Fundamentals of Radar Signal Processing", RAD, GR, "", gtg),
    ("ECE 6276", "DSP Hardware Systems Design", SP, GR, "", gtg),
    ("ECE 6279", "Spatial Array Processing", SP, GR, "", gtg),
    ("ECE 6282", "Radar Imaging", RAD, GR, "", gtg),
    ("ECE 6360", "Microwave Design", RF, GR, "", gtg),
    ("ECE 6361", "Microwave Design Laboratory", RF, GR, "", gtg),
    ("ECE 6370", "Electromagnetic Radiation and Antennas", RF, GR, "", gtg),
    ("ECE 6375", "Radio Wave Propagation in the Earth and Space Environment", RF, GR, "", gtg),
    ("ECE 6390", "Satellite Communications and Navigation Systems", WC, GR, "", gtg),
    ("ECE 6420", "Wireless IC Design", RF, GR, "", gtg),
    ("ECE 6555", "Optimal Estimation", SP, GR, "", gtg),
    ("ECE 6601", "Random Processes", SP, GR, "", gtg),
    ("ECE 6602", "Digital Communications", CT, GR, "", gtg),
    ("ECE 6603", "Advanced Digital Communications", CT, GR, "", gtg),
    ("ECE 6604", "Personal and Mobile Communications", WC, GR, "", gtg),
    ("ECE 6605", "Information Theory", CT, GR, "", gtg),
    ("ECE 6606", "Coding Theory and Applications", CT, GR, "", gtg),
    ("ECE 6610", "Wireless Networks", NET, GR, "", gtg),
    ("ECE 6613", "Broadband Access Networks", NET, GR, "", gtg),
    ("ECE 6615", "Sensor Networks", NET, GR, "", gtg),
    ("ECE 7252", "Advanced Signal Processing Theory", SP, GR, "", gtg),
    ("ECE 8803", "Special Topics: Advanced Wireless Networks", NET, GR, "Special topics; Spring 2024", "https://specialtopics.ece.gatech.edu/files/2023/11/2024spring-ECE8803-Adv_wireless_nets_syllabus.pdf"),
    ("DEF 4013P", "Software-Defined Radio Development with GNU Radio: Theory and Application", SDR, "Professional ed.", "GT Professional Education short course (non-degree)", "https://pe.gatech.edu/index%2Ephp/courses/software-defined-radio-development-gnu-radio-theory-and-application"),
])

# ---------------- Iowa State ----------------
isu = "https://catalog.iastate.edu/azcourses/e_e/"
ISU_NOTE = "Online catalog page does not show this course's number (ISU moved to 4-digit numbers)"
add("Iowa State", isu, [
    ("EE 3210", "Communication Systems I (analog & digital modulation, PLLs, superhet receivers)", WC, UG, "Number taken from prerequisite references; formerly EE 321"),
    ("(not shown)", "Communication Systems II (digital communication in noise, optimum receivers)", WC, UG, ISU_NOTE),
    ("(not shown)", "Digital Signal Processing", SP, UG, ISU_NOTE),
    ("EE 4140 / 5140", "Microwave Circuits and Measurements", RF, BOTH, "Title paraphrased from catalog description"),
    ("EE 4170 / 5170", "Antennas", RF, BOTH),
    ("EE 4890 / 5890", "Electromagnetic Remote Sensing (radar, SAR, lidar)", RAD, BOTH, "Title paraphrased from catalog description"),
    ("(not shown)", "Digital Communication Systems", CT, GR, ISU_NOTE),
    ("(not shown)", "RF Integrated Circuits", RF, GR, ISU_NOTE + "; offered odd years"),
    ("(not shown)", "Multirate DSP and Adaptive Filtering", SP, GR, ISU_NOTE),
    ("(not shown)", "Statistical Estimation and Detection", SP, GR, ISU_NOTE),
    ("(not shown)", "Advanced Antennas", RF, GR, ISU_NOTE),
])

# ---------------- Johns Hopkins ----------------
jep = "https://ep.jhu.edu/programs/electrical-and-computer-engineering/courses/"
jhw = "https://e-catalogue.jhu.edu/course-descriptions/electrical___computer_engineering/"
EP = "Engineering for Professionals (part-time/online MS)"
add("Johns Hopkins", jep, [
    ("EN.520.344", "Introduction to Digital Signal Processing", SP, UG, "Homewood (full-time) ECE", jhw),
    ("EN.520.447 / 647", "Information Theory", CT, BOTH, "Homewood (full-time) ECE", jhw),
    ("EN.520.635", "Digital Signal Processing", SP, GR, "Homewood (full-time) ECE", jhw),
    ("EN.520.651", "Random Signal Analysis", SP, GR, "Homewood (full-time) ECE", jhw),
    ("EN.525.616", "Communication Systems Engineering", WC, GR, EP),
    ("EN.525.618", "Antenna Systems", RF, GR, EP),
    ("EN.525.620", "Electromagnetic Transmission Systems", RF, GR, EP),
    ("EN.525.623", "Principles of RF and Microwave Circuits", RF, GR, EP),
    ("EN.525.627", "Digital Signal Processing", SP, GR, EP),
    ("EN.525.630", "Digital Signal Processing Lab", SP, GR, EP),
    ("EN.525.631", "Adaptive Signal Processing", SP, GR, EP),
    ("EN.525.638", "Introduction to Modern Wireless and Optical Communication Systems", WC, GR, EP + "; at-home labs with ADALM-Pluto SDR", "https://ep.jhu.edu/courses/525638-introduction-to-modern-wireless-and-optical-communication-systems"),
    ("EN.525.640", "Satellite Communications Systems", WC, GR, EP),
    ("EN.525.648", "Introduction to Radar Systems", RAD, GR, EP),
    ("EN.525.654", "Communications Circuits Lab", WC, GR, EP + "; remote lab"),
    ("EN.525.656", "Antenna Design for Space Systems", RF, GR, EP),
    ("EN.525.678", "Next Generation Mobile Networks and Security with 5G", NET, GR, EP),
    ("EN.525.684", "Microwave Systems & Receiver Design", RF, GR, EP),
    ("EN.525.707", "Error Control Coding", CT, GR, EP),
    ("EN.525.708", "Iterative Methods in Communications Systems", CT, GR, EP),
    ("EN.525.718", "Multirate Signal Processing", SP, GR, EP),
    ("EN.525.721", "Advanced Digital Signal Processing", SP, GR, EP),
    ("EN.525.722", "Wireless and Mobile Cellular Communications", WC, GR, EP),
    ("EN.525.728", "Detection & Estimation Theory", SP, GR, EP),
    ("EN.525.735", "MIMO Wireless Communications", WC, GR, EP),
    ("EN.525.736", "Radar Signal Processing", RAD, GR, EP),
    ("EN.525.738", "Advanced Antenna Systems", RF, GR, EP),
    ("EN.525.744", "Passive Emitter Geo-Location", SP, GR, EP),
    ("EN.525.745", "Applied Kalman Filtering", SP, GR, EP),
    ("EN.525.748", "Synthetic Aperture Radar", RAD, GR, EP),
    ("EN.525.751", "Software Radio for Wireless Communications", SDR, GR, EP + "; FPGA + software SDR, cognitive radio; next offered Fall 2026", "https://ep.jhu.edu/courses/525751-software-radio-for-wireless-communications"),
    ("EN.525.752", "Digital Receiver Synchronization Techniques", SDR, GR, EP),
    ("EN.525.754", "Wireless Communication Circuits", RF, GR, EP),
    ("EN.525.761", "Wireless and Wireline Network Integration", NET, GR, EP),
    ("EN.525.768", "Wireless Networks", NET, GR, EP),
    ("EN.525.771", "Propagation of Radio Waves in the Atmosphere", RF, GR, EP),
    ("EN.525.774", "RF & Microwave Circuits I", RF, GR, EP),
    ("EN.525.775", "RF & Microwave Circuits II", RF, GR, EP),
    ("EN.525.776", "Information Theory", CT, GR, EP),
    ("EN.525.779", "RF Integrated Circuits", RF, GR, EP),
    ("EN.525.783", "Spread Spectrum Communications", WC, GR, EP),
    ("EN.525.787", "Microwave Monolithic Integrated Circuit (MMIC) Design", RF, GR, EP),
    ("EN.525.788", "Power Microwave Monolithic Integrated Circuit (MMIC) Design", RF, GR, EP),
    ("EN.525.789", "Advanced Satellite Communications", WC, GR, EP),
    ("EN.525.790", "RF Power Amplifier Design Techniques", RF, GR, EP),
    ("EN.525.791", "Microwave Communications Laboratory", RF, GR, EP),
    ("EN.525.793", "Advanced Communication Systems", CT, GR, EP),
    ("EN.605.776", "Fourth Generation Wireless Communications: WiMAX and LTE", NET, GR, EP + " (Computer Science program)"),
])

# ---------------- MIT ----------------
mit = "https://stuff.mit.edu/afs/sipb/project/course-search/web_scripts/search/urls-sp25/cat/6.html"
add("MIT", mit, [
    ("6.1820", "Mobile and Sensor Computing", NET, UG, "", "https://catalog.mit.edu/degree-charts/eecs-subject-groupings/eecs-subject-groupings_projectbaseddesignlabtext.pdf"),
    ("6.2300", "Electromagnetics Waves and Applications", RF, UG, "RF, microwave & wireless applications"),
    ("6.3000", "Signal Processing", SP, UG),
    ("6.3010", "Signals, Systems and Inference", SP, UG),
    ("6.3400", "Introduction to EECS via Communication Networks", WC, UG),
    ("6.7000", "Discrete-Time Signal Processing", SP, GR, "", "https://student.mit.edu/catalog/m6c.html"),
    ("6.7020", "Array Processing", SP, GR, "Not offered AY 2026-27", "https://student.mit.edu/catalog/m6c.html"),
    ("6.7410", "Principles of Digital Communication", CT, GR, "Fall; undergrad version is 6.7411"),
    ("6.7411", "Principles of Digital Communication", CT, UG),
    ("6.7440", "Principles of Wireless Communication", WC, GR),
    ("6.7460", "Essential Coding Theory", CT, GR),
    ("6.7470", "Information Theory", CT, GR),
    ("6.7480", "Information Theory: From Coding to Learning", CT, GR, "Not offered AY 2026-27", "https://www.eecs.mit.edu/wp-content/uploads/2025/06/TQE-Grid-6.18.25.pdf"),
])

# ---------------- Michigan ----------------
um = "https://ece.engin.umich.edu/?p=423"
add("Michigan", um, [
    ("EECS 351", "Digital Signal Processing and Analysis", SP, UG),
    ("EECS 398 / 498", "Special Topics: Software Defined Radio", SDR, UG, "USRP + GNU Radio; special topics (e.g., Winter 2020)", "https://ece.engin.umich.edu/?p=3152"),
    ("EECS 411", "Microwave Circuits I", RF, BOTH),
    ("EECS 430", "Wireless Link Design", RF, BOTH),
    ("EECS 452", "Digital Signal Processing Design Laboratory", SP, BOTH),
    ("EECS 455", "Wireless Communication Systems", WC, BOTH),
    ("ECE 525", "Advanced Solid State Microwave Circuits", RF, GR, "Grad courses now use the ECE prefix"),
    ("ECE 531", "Antenna Theory and Design", RF, GR),
    ("ECE 532", "Microwave Remote Sensing I: Radiometry", RF, GR),
    ("ECE 533", "Microwave Measurements Laboratory", RF, GR),
    ("ECE 550", "Information Theory", CT, GR),
    ("ECE 551", "Matrix Methods for Signal Processing, Data Analysis and Machine Learning", SP, GR),
    ("ECE 554", "Introduction to Digital Communication and Coding", CT, GR),
    ("ECE 555", "Digital Communication Theory", CT, GR),
    ("ECE 557", "Communication Networks", NET, GR),
    ("ECE 559", "Optimization Methods in Signal Processing and Machine Learning", SP, GR),
    ("ECE 564", "Estimation, Filtering, and Detection", SP, GR),
    ("ECE 650", "Channel Coding Theory and Applications", CT, GR),
    ("ECE 659", "Adaptive Signal Processing", SP, GR),
    ("ECE 750", "Special Topics in Communication and Information Theory", CT, GR),
    ("ECE 755", "Advanced Topics in Signal Processing", SP, GR),
])

# ---------------- Naval Postgraduate School ----------------
nps3 = "https://nps.smartcatalogiq.com/en/current/academic-catalog/courses/ec/3000"
nps4 = "https://nps.smartcatalogiq.com/en/current/academic-catalog/courses/ec/4000"
add("Naval Postgraduate School", nps3, [
    ("EC3400", "Digital Signal Processing", SP, GR),
    ("EC3410", "Discrete-Time Random Signals", SP, GR),
    ("EC3500", "Analysis of Random Signals", SP, GR),
    ("EC3510", "Communications Engineering", WC, GR),
    ("EC3600", "Antennas and Propagation", RF, GR),
    ("EC3610", "Microwave Engineering", RF, GR),
    ("EC3615", "Radar Fundamentals", RAD, GR),
    ("EC3630", "Radiowave Propagation", RF, GR),
    ("EC3700", "Joint Network-Enabled Electronic Warfare I", RAD, GR),
    ("EC3731", "Mobile Telecommunications Network Assessment Short Course", NET, GR),
    ("EC3750", "Introduction to SIGINT Engineering", RAD, GR),
    ("EC3795", "Mobile Telecommunications Fundamentals", WC, GR),
    ("EC4400", "Advanced Topics in Signal Processing", SP, GR, "", nps4),
    ("EC4440", "Statistical Digital Signal Processing", SP, GR, "", nps4),
    ("EC4450", "Array Signal Processing", SP, GR, "", nps4),
    ("EC4500", "Advanced Topics in Communications", WC, GR, "", nps4),
    ("EC4510", "Cellular Communication", WC, GR, "", nps4),
    ("EC4530", "Soft Radio", SDR, GR, "Software-defined radio course", "https://nps.smartcatalogiq.com/current/academic-catalog/courses/ec/4000/ec4530"),
    ("EC4550", "Digital Communications", CT, GR, "", nps4),
    ("EC4560", "Spread Spectrum Communications", WC, GR, "", nps4),
    ("EC4570", "Signal Detection and Estimation", SP, GR, "", nps4),
    ("EC4580", "Error Correction Coding", CT, GR, "", nps4),
    ("EC4590", "Communications Satellite Systems Engineering", WC, GR, "", nps4),
    ("EC4615", "Advanced Radar", RAD, GR, "", nps4),
    ("EC4630", "Radar Cross Section Prediction and Reduction", RAD, GR, "", nps4),
    ("EC4640", "Airborne Radar Systems", RAD, GR, "", nps4),
    ("EC4685", "Principles of Electronic Warfare", RAD, GR, "", nps4),
    ("EC4730", "Covert Communications", WC, GR, "", nps4),
    ("EC4745", "Mobile Ad-hoc Wireless Networks", NET, GR, "", nps4),
    ("EC4750", "SIGINT Systems II", RAD, GR, "", nps4),
    ("EC4770", "Wireless Communications Network Security", NET, GR, "", nps4),
    ("EC4795", "Wireless Device Security", NET, GR, "", nps4),
    ("EO3510", "Space Communications Systems: Fundamentals and Analysis", WC, GR, "", "https://nps.smartcatalogiq.com/en/current/academic-catalog/courses/eo"),
])

# ---------------- NC State ----------------
ncc = "https://catalog.ncsu.edu/course-descriptions/ece"
nco = "https://online-distance.ncsu.edu/program/electrical-engineering/courses/"
nce = "https://catalog.ncsu.edu/eceelectives"
add("NC State", ncc, [
    ("ECE 402", "Communications Engineering", WC, UG),
    ("ECE 420", "Wireless Communication Systems", WC, UG),
    ("ECE 421", "Introduction to Signal Processing", SP, UG, "Grad version ECE 510", nce),
    ("ECE 422", "Transmission Lines and Antennas for Wireless", RF, UG),
    ("ECE 424 / 524", "Radio System Design", RF, BOTH),
    ("ECE 513", "Advanced Digital Signal Processing", SP, GR, "", nce),
    ("ECE 514", "Random Processes", SP, GR),
    ("ECE 515", "Digital Communications", CT, GR),
    ("ECE 532", "Principles of Microwave Circuits", RF, GR, "", nco),
    ("ECE 541", "Antennas and Arrays", RF, GR),
    ("ECE 549", "RF Design for Wireless", RF, GR),
    ("ECE 575", "Introduction to Wireless Networking", NET, GR, "Also CSC 575"),
    ("ECE 578", "LTE and 5G Communications", WC, GR, "Also CSC 578"),
    ("ECE 582", "Wireless Communication Systems", WC, GR, "", nco),
    ("ECE 592", "Special Topics: Wireless Communication Systems", SDR, GR, "Heath / Gonzalez-Prelcic; builds a link on USRP SDRs", "https://my.ece.ncsu.edu/grad/wp-content/uploads/sites/6/2023/08/ECE-592-105_WirelessCommSyst.pdf"),
    ("ECE 712", "Integrated Circuit Design for Wireless Communications", RF, GR),
    ("ECE 719", "Advanced Microwave Design", RF, GR),
    ("ECE 751", "Detection and Estimation Theory", SP, GR),
    ("ECE 752", "Information Theory", CT, GR),
    ("ECE 762", "Advanced Digital Communications Systems", CT, GR),
    ("ECE 766", "Signal Processing for Communications & Networking", SP, GR),
    ("ECE 767", "Error-Control Coding", CT, GR, "", nco),
    ("ECE 789", "Cellular and Telecommunications Security", NET, GR, "Also CSC 789"),
])

# ---------------- Northeastern ----------------
neu = "https://catalog.northeastern.edu/course-descriptions/eece/eece.pdf"
add("Northeastern", neu, [
    ("EECE 4572", "Communications Systems", WC, UG),
    ("EECE 4574", "Wireless Communication Circuits", RF, UG),
    ("EECE 4688", "Statistical Inference: An Introduction for Engineers and Data Analysts", SP, UG),
    ("EECE 5155", "Wireless Sensor Networks and the Internet of Things", NET, GR),
    ("EECE 5576", "Wireless Communication Systems", WC, GR),
    ("EECE 5612", "Statistical Inference: An Introduction for Engineers and Data Analysts", SP, GR),
    ("EECE 5652", "Microwave Circuits and Networks", RF, GR),
    ("EECE 5666", "Digital Signal Processing", SP, GR),
    ("EECE 5693", "Electromagnetic Devices for RF and Wireless Communications", RF, GR),
    ("EECE 5698", "Special Topics: Spectrum Policy Issues for Wireless Communications Innovators", WC, GR, "Special topics", "https://northeastern-preview.courseleaf.com/graduate/engineering/electrical-computer/wireless-network-engineering-ms/wireless-network-engineering-ms.pdf"),
    ("EECE 5698", "Special Topics: Terahertz Communications for 6G", WC, GR, "Special topics", "https://northeastern-preview.courseleaf.com/graduate/engineering/electrical-computer/wireless-network-engineering-ms/wireless-network-engineering-ms.pdf"),
    ("EECE 7204", "Applied Probability and Stochastic Processes", SP, GR),
    ("EECE 7245", "Microwave Circuit Design for Wireless Communication", RF, GR),
    ("EECE 7247", "Radio Frequency Integrated Circuit Design", RF, GR),
    ("EECE 7275", "Antennas and Radiation", RF, GR),
    ("EECE 7310", "Modern Signal Processing", SP, GR),
    ("EECE 7336", "Digital Communications", CT, GR),
    ("EECE 7337", "Information Theory", CT, GR),
    ("EECE 7364", "Mobile and Wireless Networking", NET, GR),
])

# ---------------- Northwestern ----------------
nw = "https://catalogs.northwestern.edu/tgs/courses-az/elec_eng/"
add("Northwestern", nw, [
    ("ELEC_ENG 307", "Communications Systems", WC, BOTH, "Labs on software-defined radios", "https://www.mccormick.northwestern.edu/electrical-computer/academics/courses/descriptions/307.html"),
    ("ELEC_ENG 308", "Applied Electromagnetics and Photonics", RF, BOTH, "Covers antennas, arrays, radar"),
    ("ELEC_ENG 359", "Digital Signal Processing", SP, BOTH),
    ("ELEC_ENG 363", "Digital Filtering", SP, BOTH),
    ("ELEC_ENG 378", "Digital Communications", CT, BOTH, "Dept. page: not currently offered"),
    ("ELEC_ENG 380", "Wireless Communications", WC, BOTH, "Dept. page: not currently offered"),
    ("ELEC_ENG 395 / 495", "A Hands-on Course in Communication Systems", SDR, BOTH, "USRP + GNU Radio", "https://www.mccormick.northwestern.edu/electrical-computer/academics/courses/descriptions/395-495-comm-syst.html"),
    ("ELEC_ENG 418", "Advanced Digital Signal Processing", SP, GR),
    ("ELEC_ENG 422", "Random Processes in Communications and Control 1", SP, GR),
    ("ELEC_ENG 426", "Signal Detection and Estimation", SP, GR),
    ("ELEC_ENG 428", "Information Theory and Learning", CT, GR),
    ("ELEC_ENG 463", "Adaptive Filters", SP, GR),
    ("ELEC_ENG 478", "Advanced Digital Communications", CT, GR),
])

# ---------------- Notre Dame ----------------
nd = "https://catalog.nd.edu/undergraduate/courses/ee/"
add("Notre Dame", nd, [
    ("EE 24040", "Understanding Wireless: Radio Technologies and Spectrum Policies that are Transforming Society", WC, UG),
    ("EE 30023 / 31023", "Communication Systems (+ Lab)", SDR, UG, "Taught as 'Digital Radio Communication Systems' with the RadioWare SDR lab kit", "https://ndwireless.github.io/radioware/frontmatter/syllabus.html"),
    ("EE 40453 / 41453", "Communication Systems (+ Lab)", SDR, BOTH, "Lab uses software-defined radio"),
    ("EE 40053 / 41053", "RF & Microwave Circuits for Wireless Communications (+ Lab)", RF, BOTH),
    ("EE 40458 / 41458", "RF & Microwave Circuits for Wireless Communications (+ Lab)", RF, BOTH),
    ("EE 40025", "Digital Signal Processing", SP, BOTH),
    ("EE 40471", "Digital Signal Processing", SP, BOTH),
    ("EE 40055 / 47075", "Modern Methods for Electromagnetics Applications", RF, BOTH, "Antennas, metasurfaces, propagation for channel modeling"),
    ("EE 47003", "Spectrum Policy for Wireless Applications", WC, BOTH),
    ("EE 47071", "Selected Topics in Signal Processing and Machine Learning Over Networks", SP, BOTH),
])

# ---------------- NYU Tandon ----------------
nyu = "https://bulletins.nyu.edu/courses/ece_gy/ece_gy.pdf"
add("NYU Tandon", nyu, [
    ("ECE-UY 4183", "Wireless Communications (Senior Design Project)", WC, UG, "Hands-on lab/project course", "https://itp.nyu.edu/exchange/interchange/course/wireless-communications-ece-uy-4183/"),
    ("ECE-GY 6013", "Digital Communications", CT, GR),
    ("ECE-GY 6023", "Wireless Communications", WC, GR, "Includes ADALM-Pluto SDR labs"),
    ("ECE-GY 6063", "Information Theory", CT, GR),
    ("ECE-GY 6113", "Digital Signal Processing I", SP, GR),
    ("ECE-GY 6183", "Digital Signal Processing Laboratory", SP, GR),
    ("ECE-GY 6303", "Probability and Stochastic Processes", SP, GR),
    ("ECE-GY 6323", "Introduction to Wireless Networking", NET, GR),
    ("ECE-GY 9013", "Selected Topics in Wireless Communications", WC, GR, "Repeatable topics course"),
    ("ECE-GY 9423", "Communication Circuits & Components", RF, GR, "Offered Fall 2024", "https://bpb-us-e1.wpmucdn.com/wp.nyu.edu/dist/2/28551/files/2024/05/ECE-GY-9423-1.pdf"),
])

# ---------------- Ohio State ----------------
osu = "https://syllabi.engineering.osu.edu/?page=26"
add("Ohio State", osu, [
    ("ECE 3010", "Introduction to Radio Frequency and Optical Engineering", RF, UG, "", "https://syllabi.engineering.osu.edu/?page=24"),
    ("ECE 5000", "Introduction to Analog and Digital Communications", WC, BOTH, "", "https://syllabi.engineering.osu.edu/node/1276"),
    ("ECE 5011", "Antennas", RF, BOTH, "", "https://syllabi.engineering.osu.edu/node/156"),
    ("ECE 5017", "Microwave Engineering", RF, BOTH),
    ("ECE 5022", "Introduction to RF Systems", RF, BOTH),
    ("ECE 5027", "Microwave Electronics", RF, BOTH),
    ("ECE 5101", "Introduction to Wireless Networking", NET, BOTH, "Also CSE 5463"),
    ("ECE 5194.01", "Group Studies: An Introduction to Radar Systems", RAD, BOTH),
    ("ECE 5200", "Introduction to Digital Signal Processing", SP, BOTH, "", "https://syllabi.engineering.osu.edu/?page=28"),
    ("ECE 6001", "Probability and Random Variables", SP, GR, "", "https://syllabi.engineering.osu.edu/?page=29"),
    ("ECE 6102", "Wireless Networks", NET, GR, "", "https://syllabi.engineering.osu.edu/?page=29"),
    ("ECE 6202", "Stochastic Signal Processing", SP, GR, "", "https://syllabi.engineering.osu.edu/?page=30"),
    ("ECE 7001", "Stochastic Processes, Detection, and Estimation", SP, GR, "", "https://syllabi.engineering.osu.edu/?page=30"),
    ("ECE 7003", "Wireless Communication Theory", WC, GR, "", "https://syllabi.engineering.osu.edu/?page=30"),
    ("ECE 7005", "Information Theory", CT, GR, "", "https://syllabi.engineering.osu.edu/?page=30"),
    ("ECE 7022", "Advanced RF Integrated Circuits", RF, GR, "", "https://syllabi.engineering.osu.edu/?page=30"),
    ("ECE 7813", "Advanced Antenna Theory and Design", RF, GR, "", "https://syllabi.engineering.osu.edu/?page=31"),
    ("ECE 7814", "Microwave Remote Sensing", RF, GR, "", "https://syllabi.engineering.osu.edu/?page=31"),
    ("ECE 7822", "Advanced Nonlinear Microwave Circuit Engineering", RF, GR, "", "https://syllabi.engineering.osu.edu/?page=31"),
    ("ECE 7831", "Microwave Semiconductor Devices", RF, GR, "", "https://syllabi.engineering.osu.edu/?page=31"),
    ("ECE 8001", "Advanced Topics in Communications", WC, GR, "", "https://syllabi.engineering.osu.edu/?page=31"),
])

# ---------------- Purdue ----------------
pu = "https://engineering.purdue.edu/ECE/Academics/Undergraduates/UGO/CourseInfo/coursesGradByArea"
add("Purdue", pu, [
    ("ECE 44000", "Transmission of Information", WC, UG, "Analog & digital comm with lab", "https://engineering.purdue.edu/jump/8bfd0b"),
    ("ECE 53800", "Digital Signal Processing I", SP, BOTH),
    ("ECE 54400", "Digital Communications", CT, BOTH, "Includes spread spectrum", "https://engineering.purdue.edu/jump/5911f7"),
    ("ECE 59500", "Advanced Digital Communications with AI", CT, BOTH, "Special topics number"),
    ("ECE 60000", "Random Variables and Signals", SP, GR),
    ("ECE 60022", "Wireless Communication Networks", NET, GR),
    ("ECE 60420", "Radio Frequency Integrated Circuits", RF, GR),
    ("ECE 60422", "Primer on RF Circuit Design", RF, GR),
    ("ECE 60423", "RF System Design", RF, GR),
    ("ECE 60424", "RF Design: Passive/Active Components", RF, GR),
    ("ECE 61700", "Antennas: Design and Application", RF, GR),
    ("ECE 63900", "Error Control Coding", CT, GR),
    ("ECE 64200", "Information Theory and Source Coding", CT, GR),
    ("ECE 64500", "Estimation Theory", SP, GR),
    ("ECE 67800", "Radar Engineering", RAD, GR),
    ("ECE 67900", "Advanced Digital Communications", CT, GR),
    ("ECE 69500", "Stochastic Processes in Information Systems", SP, GR),
])

# ---------------- Purdue Fort Wayne ----------------
pfw = "https://www.pfw.edu/sites/default/files/documents-2025/08/2025%20Electrical%20%26%20Computer%20Engineering.pdf"
add("Purdue Fort Wayne", pfw, [
    ("ECE 43600", "Digital Signal Processing", SP, UG, "", "https://www.pfw.edu/departments/etcs/depts/ece/undergraduate/CmpE_TechnicalElectives F2016.pdf"),
    ("ECE 53800", "Digital Signal Processing I", SP, GR, "MSE core"),
    ("ECE 54300", "Wireless Communication Networks", WC, GR, "MSE (EE) core; wireless PHY + networks (Tse & Viswanath text)"),
    ("ECE 54900", "Software-Defined Radio", SDR, GR, "Department syllabus dated 2018; was EE core, not on 2025 core list", "https://sites.pfw.edu/ece/Syllabi/ECE54900.pdf"),
    ("ECE 56700", "FPGA Designs for Signal Processing Applications", SP, GR),
    ("ECE 60000", "Random Variables and Signals", SP, GR),
])

# ---------------- Rice ----------------
rice = "https://ga.rice.edu/programs-study/courses/elec/"
add("Rice", rice, [
    ("ELEC 303", "Random Signals in Electrical Engineering Systems", SP, UG),
    ("ELEC 411", "Microwave Engineering", RF, UG, "Grad version ELEC 517"),
    ("ELEC 414", "Wireless Integrated Circuits and Systems", RF, UG, "Grad version ELEC 514"),
    ("ELEC 430", "Modern Communication Theory and Practice", WC, UG, "Grad version ELEC 551"),
    ("ELEC 431", "Digital Signal Processing", SP, UG, "Grad version ELEC 558"),
    ("ELEC 514", "Wireless Integrated Circuits and Systems", RF, GR),
    ("ELEC 517", "Microwave Engineering", RF, GR),
    ("ELEC 524", "Mobile and Wireless Networking", NET, GR),
    ("ELEC 531", "Statistical Signal Processing", SP, GR),
    ("ELEC 533", "Introduction to Random Processes and Applications", SP, GR),
    ("ELEC 535", "Information Theory", CT, GR),
    ("ELEC 538", "Advanced Wireless Networking", NET, GR),
    ("ELEC 551", "Modern Communication Theory and Practice", WC, GR),
    ("ELEC 558", "Digital Signal Processing", SP, GR),
])

# ---------------- Rutgers ----------------
ru_u = "https://newbrunswick-undergrad-25-26.catalogs.rutgers.edu/pages/vTSnn7DBUCFWarf7ivFA"
ru_g = "https://ece.rutgers.edu/graduate-courses"
ru_sdr = "https://www.winlab.rutgers.edu/~spasojev/courses/sdr/course.html"
add("Rutgers", ru_u, [
    ("14:332:301", "Forces and Strategies That Shaped the Wireless Revolution", WC, UG),
    ("14:332:322", "Principles of Communications Systems", WC, UG),
    ("14:332:346", "Digital Signal Processing", SP, UG),
    ("14:332:348", "Digital Signal Processing Laboratory", SP, UG),
    ("14:332:421", "Wireless Communications", WC, UG, "Co-taught with 16:332:546"),
    ("14:332:427", "Communication Systems Design", WC, UG, "Lab course"),
    ("14:332:447", "Digital Signal Processing Design", SP, UG),
    ("14:332:464", "RF Integrated Circuit Design", RF, UG),
    ("14:332:493", "Topics in ECE: Software Defined Radio Hands-On Approach", SDR, UG, "WINLAB, NI USRP", ru_sdr),
    ("16:332:521", "Digital Signals Analytics", SP, GR, "", ru_g),
    ("16:332:525", "Optimum Signal Processing", SP, GR, "", ru_g),
    ("16:332:541", "Stochastic Signals and Systems", SP, GR, "", ru_g),
    ("16:332:542", "Information Theory and Coding", CT, GR, "", ru_g),
    ("16:332:545", "Digital Communication Systems", CT, GR, "", ru_g),
    ("16:332:546", "Wireless Communications Technologies", WC, GR, "", ru_g),
    ("16:332:548", "Error Control Coding", CT, GR, "", ru_g),
    ("16:332:549", "Detection and Estimation Theory", SP, GR, "", ru_g),
    ("16:332:553", "Wireless Access to Information Networks", NET, GR, "Not offered regularly", ru_g),
    ("16:332:556", "Microwave Communication Systems", RF, GR, "Not offered regularly", ru_g),
    ("16:332:559", "Advanced Topics in Communications Engineering: Software Defined Radio Hands-On Approach", SDR, GR, "WINLAB, NI USRP", ru_sdr),
    ("16:332:580", "Electric Waves and Radiation", RF, GR, "", ru_g),
    ("16:332:589", "RF Integrated Circuit Design", RF, GR, "", ru_g),
])

# ---------------- SMU ----------------
smu = "https://catalog.smu.edu/content.php?catoid=59&navoid=5629&filter%5Bitem_type%5D=3&filter%5Bonly_active%5D=1&filter%5B3%5D=1&filter%5Bcpage%5D=13&print=&coid%5B0%5D=223626&display_location=filter_template&expand=1"
add("SMU", smu, [
    ("ECE 3372", "Introduction to Signal Processing", SP, UG, "SMU catalog pages would not load; list may be incomplete", "https://www.coursicle.com/smu/courses/ECE/"),
    ("ECE 5370", "Communication and Information Systems", WC, BOTH, "SMU catalog pages would not load; list may be incomplete"),
    ("ECE 5377 / 7377", "Embedded Wireless Design Laboratory", SDR, BOTH, "Fall 2026: USRP N310 + GNU Radio SDR labs", "https://s2.smu.edu/~camp/courses/ece5377_7377/index.html"),
])

# ---------------- Stanford ----------------
nova = "https://nova.stanford.edu/courses.html"
add("Stanford", nova, [
    ("EE 133", "Analog Communications Design Laboratory", RF, UG, "Builds a two-way RF radio; course page is older, check current offering", "https://web.stanford.edu/class/ee133/handouts/general/courseinfo.pdf"),
    ("EE 179", "Analog and Digital Communication Systems", WC, UG, "Uses captured real-world radio data", "https://web.stanford.edu/class/ee179/index.html"),
    ("EE 246", "Microwave Engineering", RF, GR, "From a STARLab course list; check current offering"),
    ("EE 264", "Digital Signal Processing", SP, GR, "", "https://bulletin.stanford.edu/courses/1039011"),
    ("EE 278", "Introduction to Statistical Signal Processing", SP, GR, "From a STARLab course list"),
    ("EE 279", "Introduction to Digital Communication", CT, GR, "", "https://bulletin.stanford.edu/courses/1039191"),
    ("EE 314A", "RF Integrated Circuit Design", RF, GR, "", "https://bulletin.stanford.edu/courses/1039741"),
    ("EE 354", "Introduction to Radio Wave Scattering", RF, GR, "From a STARLab course list; check current offering"),
    ("EE 355", "Radar Remote Sensing", RAD, GR, "From a STARLab course list; check current offering"),
    ("EE 358", "Wireless System Design", SDR, GR, "Builds PHY blocks in Simulink and on software-defined radio", "https://bulletin.stanford.edu/courses/2232011"),
    ("EE 359", "Wireless Communications", WC, GR, "", "https://ee359.stanford.edu/pdfs/course_informationWIN20.pdf"),
    ("EE 376D", "Wireless Information Theory", CT, GR, "", "https://bulletin.stanford.edu/courses/2129511"),
    ("EE 379A", "Data Transmission Design", CT, GR, "Winter 2026", "https://cioffi-group.stanford.edu/ee379a/lectures.html"),
    ("EE 379B", "Advanced Data Transmission Design", CT, GR, "Spring 2026", "https://cioffi-group.stanford.edu/ee379b/lectures.html"),
    ("EE 392L", "Modern Cellular Communications", WC, GR, "Title from instructor bio", "https://explorecourses.stanford.edu/instructor/sassan"),
])

# ---------------- Stevens ----------------
stv = "https://web.stevens.edu/catalog/archive/2024-2025/en/catalog/academic-catalog/courses/ee-electrical-engineering.html"
add("Stevens", stv, [
    ("EE 441", "Introduction to Wireless Systems", WC, UG, "Projects use software-defined radio; cross-listed CPE 441"),
    ("EE 448", "Digital Signal Processing", SP, UG),
    ("EE 465", "Introduction to Communication Systems", WC, UG),
    ("EE 510", "Introduction to Radar Systems", RAD, GR),
    ("EE 548", "Digital Signal Processing", SP, GR),
    ("EE 568", "Software-Defined Radio", SDR, GR, "", "https://stevens.smartcatalogiq.com/en/2023-2024/academic-catalog/courses/ee-electrical-engineering/500/ee-568"),
    ("EE 582", "Wireless Networking: Architectures, Protocols and Standards", NET, GR),
    ("EE 583", "Wireless Communications", WC, GR),
    ("EE 584", "Wireless Systems Security", NET, GR),
    ("EE 585", "Physical Design of Wireless Systems", RF, GR),
    ("EE 587", "Microwave Engineering I", RF, GR),
    ("EE 588", "Microwave Engineering II", RF, GR),
    ("EE 609", "Communication Theory", CT, GR),
    ("EE 610", "Error Control Coding for Networks", CT, GR),
    ("EE 611", "Digital Communications Engineering", CT, GR),
    ("EE 613", "Digital Signal Processing for Communications", SP, GR),
    ("EE 615", "OFDM and Multicarrier Communications", WC, GR),
    ("EE 616", "Signal Detection and Estimation for Communications", SP, GR),
    ("EE 617", "Statistical Signal Processing", SP, GR),
    ("EE 651", "Spread Spectrum and CDMA", WC, GR, "Also listed as EE 684"),
    ("EE 653", "Cross-layer Design for Wireless Networks", NET, GR),
    ("EE 664", "Advanced Digital Signal Processing", SP, GR),
    ("EE 671", "Hi-Speed Signal Processing", SP, GR),
    ("EE 674", "Satellite Communications", WC, GR),
    ("EE 675", "Satellite Communications II", WC, GR),
    ("EE 686", "High-Level Operation, Performance, Standards, and Control of Wireless Communications Systems", WC, GR),
    ("EE 689", "Applied Antenna Theory", RF, GR),
    ("EE 740", "Selected Topics in Communication Theory", CT, GR),
    ("EE 775", "Selected Topics in Information Theory and Coding", CT, GR),
])

# ---------------- UC Santa Cruz ----------------
ucsc_u = "https://ucsc.smartcatalogiq.com/en/current/general-catalog/courses/ece-electrical-and-computer-engineering/upper-division"
ucsc_g = "https://ucsc.smartcatalogiq.com/en/current/general-catalog/courses/ece-electrical-and-computer-engineering/graduate"
add("UC Santa Cruz", ucsc_u, [
    ("ECE 151", "Communications Systems", WC, UG),
    ("ECE 152", "Introduction to Wireless Communications", WC, UG, "Taught with ECE 252"),
    ("ECE 153", "Digital Signal Processing", SP, UG, "Taught with ECE 250"),
    ("ECE 157 / 157L", "RF Hardware Design (+ Lab)", RF, UG),
    ("ECE 226", "CMOS Radio Frequency Integrated Circuit Design", RF, GR, "", ucsc_g),
    ("ECE 250", "Digital Signal Processing", SP, GR, "", ucsc_g),
    ("ECE 251", "Principles of Digital Communications", CT, GR, "", ucsc_g),
    ("ECE 252", "Wireless Communications", WC, GR, "", ucsc_g),
    ("ECE 253", "Introduction to Information Theory", CT, GR, "Also CSE 208", ucsc_g),
    ("ECE 254", "Radar, Synthetic Aperture Radar, and ISAR", RAD, GR, "", ucsc_g),
    ("ECE 255", "Error Control Coding", CT, GR, "", ucsc_g),
    ("ECE 256", "Statistical Signal Processing", SP, GR, "", ucsc_g),
    ("ECE 257", "Signal Processing with Machine Learning", SP, GR, "", ucsc_g),
])

# ---------------- UC San Diego ----------------
ucsd = "https://catalog.ucsd.edu/courses/ECE.html"
add("UC San Diego", ucsd, [
    ("ECE 123", "Antenna Systems Engineering", RF, UG),
    ("ECE 153", "Probability and Random Processes for Engineers", SP, UG),
    ("ECE 155", "Digital Communications Theory", CT, UG),
    ("ECE 157A", "Communications Systems Laboratory I", WC, UG),
    ("ECE 157B", "Communications Systems Laboratory II", WC, UG),
    ("ECE 159", "Introduction to Data Processing and Information Theory", CT, UG),
    ("ECE 161A", "Introduction to Digital Signal Processing", SP, UG),
    ("ECE 161B", "Digital Signal Processing", SP, UG),
    ("ECE 161C", "Applications of Digital Signal Processing", SP, UG),
    ("ECE 166", "Microwave Systems and Circuits", RF, UG),
    ("ECE 222A", "Antennas and Their System Applications", RF, GR),
    ("ECE 222D", "Advanced Antenna Design", RF, GR),
    ("ECE 250", "Random Processes", SP, GR),
    ("ECE 251A", "Digital Signal Processing I", SP, GR),
    ("ECE 251B", "Digital Signal Processing II", SP, GR),
    ("ECE 251C", "Filter Banks and Wavelets", SP, GR),
    ("ECE 251D", "Array Processing", SP, GR),
    ("ECE 254", "Detection Theory", SP, GR),
    ("ECE 255A", "Information Theory", CT, GR),
    ("ECE 255C", "Network Information Theory", CT, GR),
    ("ECE 257B", "Principles of Wireless Networks", NET, GR),
    ("ECE 257C", "Stochastic Wireless Networks Models", NET, GR),
    ("ECE 258A", "Digital Communications I", CT, GR),
    ("ECE 258B", "Digital Communications II", CT, GR),
    ("ECE 259A", "Algebraic Coding", CT, GR),
    ("ECE 259B", "Probabilistic Coding", CT, GR),
    ("ECE 265A", "Communication Circuit Design I", RF, GR),
    ("ECE 265B", "Communication Circuit Design II", RF, GR),
    ("ECE 265C", "Power Amplifiers for Wireless Communications", RF, GR),
    ("ECE 265D", "Communication Circuits III", RF, GR),
    ("ECE 275A", "Parameter Estimation I", SP, GR),
    ("ECE 275B", "Parameter Estimation II", SP, GR),
    ("ECE 287", "Special Topics in Communication Theory and Systems", CT, GR, "Content varies"),
])

# ---------------- UCLA ----------------
ucla = "https://wireless.ee.ucla.edu/edu/teaching"
add("UCLA", ucla, [
    ("ECE 113", "Digital Signal Processing", SP, UG),
    ("ECE 113DA / 113DB", "Digital Signal Processing Design", SP, UG, "Capstone"),
    ("ECE 132A", "Introduction to Communication Systems", WC, UG, "SDR labs since Winter 2025", "https://wireless.ee.ucla.edu/edu/132a"),
    ("ECE 132B", "Data Communications and Telecommunication Networks", NET, UG),
    ("ECE 162A", "Wireless Communication Links and Antennas", RF, UG, "", "https://bruinwalk.com/classes/ec-engr-162a"),
    ("ECE 163A", "Introductory Microwave Circuits", RF, UG, "", "https://bruinwalk.com/classes/ec-engr-163a"),
    ("ECE 230A", "Detection and Estimation in Communication", SP, GR),
    ("ECE 230B", "Digital Communication Systems", CT, GR),
    ("ECE 231A", "Information Theory", CT, GR),
    ("ECE 231E", "Channel Coding Theory", CT, GR),
    ("ECE 233", "Wireless Communications Systems Design, Modeling and Implementation", WC, GR, "Covers radio impairments, spectrum sensing, cognitive radio", "https://uclaextension.edu/node/158036"),
    ("ECE 239AS", "Special Topics: Wireless Communication Systems", WC, GR, "Fall 2025", "https://wireless.ee.ucla.edu/edu/239as"),
    ("ECE 241A", "Stochastic Processes", SP, GR),
    ("ECE 262", "Antenna Theory and Design", RF, GR, "", "https://bruinwalk.com/classes/ec-engr-262"),
    ("ECE 263", "Reflector Antennas Synthesis, Analysis, and Measurement", RF, GR, "", "https://bruinwalk.com/classes/ec-engr-263"),
])

# ---------------- University of Arizona ----------------
ua = "https://ece.engineering.arizona.edu/graduate-courses-list"
add("University of Arizona", ua, [
    ("ECE 429 / 529", "Digital Signal Processing", SP, BOTH),
    ("ECE 435A / 535A", "Digital Communications Systems", CT, BOTH),
    ("ECE 484 / 584", "Antenna Theory and Design", RF, BOTH),
    ("ECE 503", "Probability and Random Processes for Engineering Applications", SP, GR),
    ("ECE 531", "Software Defined Radio", SDR, GR, "USRP + GNU Radio; Fall; available online", "https://ece.engineering.arizona.edu/grad-programs/courses/ECE531"),
    ("ECE 537", "Digital Communications Systems II", CT, GR),
    ("ECE 538", "Radar Signal Processing", RAD, GR),
    ("ECE 586", "Microwave Engineering I: Passive Circuit Design", RF, GR),
    ("ECE 588", "Microwave Engineering II: Active Circuit Design", RF, GR),
    ("ECE 635", "Error Correction", CT, GR),
    ("ECE 636", "Information Theory", CT, GR),
    ("ECE 638", "Wireless Communications", WC, GR, "Includes SDR and cognitive radio", "https://ece.engineering.arizona.edu/core-designation/ece"),
    ("ECE 639", "Detection and Estimation in Engineering Systems", SP, GR),
    ("ECE 678", "Wireless Protocols", NET, GR),
])

# ---------------- Illinois ----------------
il = "https://ece.illinois.edu/academics/ugrad/subdisciplines/comsys"
add("Illinois", il, [
    ("ECE 439", "Wireless Networks", NET, BOTH, "Also CS 439", "https://courses.illinois.edu/schedule/2026/fall/ECE/439"),
    ("ECE 451", "Advanced Microwave Measurements", RF, BOTH, "", "https://ece.illinois.edu/academics/courses/ECE451"),
    ("ECE 453", "Wireless Communication Systems", RF, BOTH, "RF circuits lab (dept. page calls it Radio Communication Circuits)", "https://courses.grainger.illinois.edu/ece453"),
    ("ECE 454", "Antennas", RF, BOTH, "", "https://ece.illinois.edu/academics/courses/ECE454"),
    ("ECE 459", "Communications Systems", WC, BOTH, "", "https://courses.grainger.illinois.edu/ece459"),
    ("ECE 461", "Digital Communications", CT, BOTH, "", "https://courses.grainger.illinois.edu/ECE461/"),
    ("ECE 463", "Digital Communications Laboratory", SDR, BOTH, "PlutoSDR labs", "https://courses.grainger.illinois.edu/ECE463/fa2026"),
    ("ECE 513", "Vector Space Signal Processing", SP, GR, "", "https://ratemycourses.io/uiuc/department/ece"),
    ("ECE 534", "Random Processes", SP, GR),
    ("ECE 559", "Topics in Communications", WC, GR, "Topics vary, e.g. Fundamentals of Wireless Communication", "https://ece.illinois.edu/academics/courses/ece559pv"),
    ("ECE 562", "Advanced Digital Communication", CT, GR),
    ("ECE 563", "Information Theory", CT, GR),
])

# ---------------- University of Maryland ----------------
umd_u = "https://ece.umd.edu/undergraduate/current-students/courses/electives"
umd_g = "https://ece.umd.edu/node/1991"
add("University of Maryland", umd_u, [
    ("ENEE 408W", "Capstone Design Project: High Power Microwave (HPM) Systems", RF, UG),
    ("ENEE 420", "Communication Systems", WC, UG),
    ("ENEE 425", "Digital Signal Processing", SP, UG),
    ("ENEE 426", "Communication Networks", NET, UG),
    ("ENEE 428", "Communications Design Laboratory", WC, UG, "DSP hardware lab"),
    ("ENEE 489J", "Topics in Electrophysics: Microwave Devices Design & Testing Laboratory", RF, UG),
    ("ENEE 489L", "Topics in Electrophysics: Design of Active and Passive Microwave Devices", RF, UG),
    ("ENEE 490", "Physical Principles of Wireless Communications", WC, UG),
    ("CMSC 498X", "Intro to Wireless Comms and SDR", SDR, UG, "Computer Science dept. special topics (2020-21)", "https://peer.asee.org/36913.pdf"),
    ("ENEE 620", "Random Processes in Communication and Control", SP, GR, "", umd_g),
    ("ENEE 621", "Estimation and Detection Theory", SP, GR, "", umd_g),
    ("ENEE 623", "Digital Communications", CT, GR, "", "https://ece.umd.edu/node/2151"),
    ("ENEE 625", "Multi-User Communications", CT, GR, "", "https://ece.umd.edu/node/2151"),
    ("ENEE 626", "Error Correcting Codes", CT, GR, "", "https://ece.umd.edu/node/2151"),
    ("ENEE 627", "Information Theory", CT, GR, "", umd_g),
    ("ENEE 630", "Advanced Digital Signal Processing", SP, GR, "", umd_g),
    ("ENEE 634", "Space-Time Signal Processing", SP, GR, "", umd_g),
    ("ENEE 720", "Wireless Communication Theory", WC, GR, "Past offering (last 2014)", "https://ece.umd.edu/node/2151"),
    ("ENEE 723", "Wireless Communication Networks", NET, GR, "Past offering (last 2010)", "https://ece.umd.edu/node/2151"),
])

# ---------------- USC ----------------
add("USC", "https://classes.usc.edu/term-20231/course/ee-535", [
    ("EE 448L", "Communication Electronics", RF, UG, "From 2013 catalogue; USC's current catalog would not load, so list may be incomplete", "https://cataloguepubs.usc.edu/cat2013/index.html%3Fp=500.html"),
    ("EE 535", "Wireless Communications", WC, GR, "Formerly 'Mobile Communications'"),
    ("EE 541", "Radio Frequency Filter Design", RF, GR, "From older schedule; check current offering", "https://classes.usc.edu/term-20073/course/ee-541"),
    ("EE 544", "Radio Frequency Systems and Hardware", RF, GR, "", "https://web-app.usc.edu/soc/syllabus/20201/30654.pdf"),
    ("EE 564", "Communication Theory", CT, GR, "", "https://classes.usc.edu/term-20141/course/ee-564"),
])

# ---------------- University of Utah ----------------
ut = "https://ece.utah.edu/?p=8698"
add("University of Utah", ut, [
    ("ECE 5320 / 6322", "Microwave Engineering I", RF, BOTH),
    ("ECE 5321 / 6323", "Microwave Engineering II", RF, BOTH, "Spring, odd years"),
    ("ECE 5324 / 6324", "Antenna Theory and Design", RF, BOTH),
    ("ECE 5520", "Digital Communication Systems", CT, BOTH),
    ("ECE 5525 / 6325", "Wireless Communication Systems", WC, BOTH, "Spring, odd years (also listed as 5325)"),
    ("ECE 5530 / 6530", "Digital Signal Processing", SP, BOTH),
    ("ECE 6520", "Information Theory", CT, GR),
    ("ECE 6521", "Error Control Coding", CT, GR, "Every 3 years (next 2028)"),
    ("ECE 6540", "Estimation Theory", SP, GR),
    ("ECE 6550", "Adaptive Filters", SP, GR),
    ("ECE 6590", "Software Radio", SDR, GR, "Spring"),
    ("ECE 6730", "Radio Frequency Integrated Circuit Design", RF, GR, "Offering N/A"),
    ("ECE 5960 / 6960", "Special Topics: Wireless Networking Systems", NET, BOTH),
    ("ECE 5961 / 6961", "Special Topics: Fundamentals of Wireless Communications", WC, BOTH),
    ("ECE 5510 / 6960", "Random Processes", SP, BOTH),
])

# ---------------- UT Austin ----------------
uta = "https://catalog.utexas.edu/courses/ece/"
add("UT Austin", uta, [
    ("ECE 325K", "Antennas and Wireless Propagation", RF, UG),
    ("ECE 351M", "Digital Signal Processing", SP, UG),
    ("ECE 360K", "Introduction to Digital Communications", CT, UG),
    ("ECE 361R", "Radio-Frequency Electronics", RF, UG),
    ("ECE 363M", "Microwave and Radio Frequency Engineering", RF, UG),
    ("ECE 371M", "Communication Systems", WC, UG),
    ("ECE 445S", "Real-Time Digital Signal Processing Laboratory", SP, UG),
    ("ECE 471C", "Wireless Communications Laboratory", SDR, UG),
    ("ECE 381K.1", "Detection Theory", SP, GR),
    ("ECE 381K.2", "Digital Communications", CT, GR),
    ("ECE 381K.6", "Estimation Theory", SP, GR),
    ("ECE 381K.7", "Information Theory", CT, GR),
    ("ECE 381K.8", "Digital Signal Processing", SP, GR),
    ("ECE 381K.9", "Advanced Signal Processing", SP, GR),
    ("ECE 381K.11", "Wireless Communications", WC, GR),
    ("ECE 381K.17", "Wireless Communications Laboratory", SDR, GR),
    ("ECE 381K.19", "Wireless Network Modeling and Performance Evaluation", NET, GR),
    ("ECE 381S", "Space-Time Communication", WC, GR),
    ("ECE 381V", "Topics in Communications, Networks, and Systems", WC, GR, "Topics vary"),
    ("ECE 382M.25", "Radio Frequency Integrated Circuit Design", RF, GR),
    ("ECE 383M", "Microwave Field Theory", RF, GR),
    ("ECE 392K", "Antenna Theory and Practice", RF, GR),
    ("ECE 392N", "Principles of Radar", RAD, GR),
    ("ECE 396K.24", "Microwave Devices", RF, GR),
])

# ---------------- UT Dallas ----------------
utd_u = "https://catalog.utdallas.edu/2026/undergraduate/courses/ee"
utd_g = "https://catalog.utdallas.edu/2026/graduate/courses/eesc"
utd_rf = "https://catalog.utdallas.edu/2026/graduate/courses/eerf"
add("UT Dallas", utd_u, [
    ("EE 3350", "Communications Systems", WC, UG),
    ("EE 4168", "RF/Microwave Laboratory", RF, UG),
    ("EE 4360", "Digital Communications", CT, UG),
    ("EE 4361", "Introduction to Digital Signal Processing", SP, UG),
    ("EE 4365", "Introduction to Wireless Communication", WC, UG),
    ("EE 4368", "RF Circuit Design Principles", RF, UG),
    ("EESC 6341", "Information Theory I", CT, GR, "From 2018 catalog", "https://catalog.utdallas.edu/2018/graduate/courses/eesc"),
    ("EESC 6352", "Digital Communication Systems", CT, GR, "", utd_g),
    ("EESC 6353", "Broadband Digital Communication", CT, GR, "From 2018 catalog", "https://catalog.utdallas.edu/2018/graduate/courses/eesc"),
    ("EESC 6360", "Digital Signal Processing I", SP, GR, "", utd_g),
    ("EESC 6361", "Digital Signal Processing II", SP, GR, "", utd_g),
    ("EESC 6389", "Wireless Communications Laboratory", SDR, GR, "PHY concepts implemented on software-defined radio", "https://catalog.utdallas.edu/2024/graduate/courses/eesc6389"),
    ("EESC 6390", "Wireless Communication Systems", WC, GR, "", utd_g),
    ("EESC 6392", "Propagation and Devices for Wireless Communications", RF, GR, "", "https://catalog.utdallas.edu/2026/graduate/courses/eesc6392"),
    ("EERF 6311", "RF and Microwave Circuits", RF, GR, "", utd_rf),
    ("EERF 6330", "RF Integrated Circuit Design", RF, GR, "", utd_rf),
    ("EERF 6340", "Active Microwave Design Laboratory", RF, GR, "", utd_rf),
    ("EERF 6355", "RF and Microwave Amplifier Design", RF, GR, "", utd_rf),
    ("EERF 6393", "Microwave Power Amplifiers", RF, GR, "", utd_rf),
    ("EERF 6394", "Antenna Engineering and Wave Propagation", RF, GR, "", utd_rf),
    ("EERF 6395", "RF and Microwave Systems Engineering", RF, GR, "", utd_rf),
    ("EERF 6396", "Microwave Design and Measurement", RF, GR, "", utd_rf),
    ("EERF 7V89", "Special Topics in RF and Microwave Systems", RF, GR, "", utd_rf),
])

# ---------------- Virginia Tech ----------------
vt_u = "https://ece.vt.edu/undergrad/courses"
vt_g = "https://ece.vt.edu/grad/courses"
add("Virginia Tech", vt_u, [
    ("ECE 3604", "Introduction to RF & Microwave Engineering", RF, UG),
    ("ECE 3614", "Introduction to Communication Systems", WC, UG),
    ("ECE 4570", "Wireless Networks and Mobile Systems", NET, UG),
    ("ECE 4605 / 4606", "Radio Engineering", RF, UG),
    ("ECE 4624", "Digital Signal Processing & Filter Design", SP, UG),
    ("ECE 4634", "Digital Communications", CT, UG),
    ("ECE 4644", "Satellite Communications", WC, UG),
    ("ECE 4664", "Analog & Digital Communications Laboratory", WC, UG),
    ("ECE 4675", "Radio Engineering Laboratory", RF, UG),
    ("ECE 4984", "Special Topics: Software-Defined and Cognitive Radio Design", SDR, UG, "Special topics (introduced 2014); check current offering", "https://ece.vt.edu/news/articles/2013/New-undergraduate-course-in-software-defined-and-c1636660125136.html"),
    ("ECE 5104G", "Advanced Microwave and RF Engineering", RF, GR, "", vt_g),
    ("ECE 5604", "Computer-Aided Design and Analysis of Communication Systems", WC, GR, "", vt_g),
    ("ECE 5605 / 5606", "Stochastic Signals and Systems", SP, GR, "", vt_g),
    ("ECE 5610", "Satellite Communication Systems", WC, GR, "", vt_g),
    ("ECE 5614", "5G-Advanced, O-RAN, and 6G", WC, GR, "", vt_g),
    ("ECE 5620", "Advanced DSP & Filter Design", SP, GR, "", vt_g),
    ("ECE 5634", "Information Theory", CT, GR, "", vt_g),
    ("ECE 5635 / 5636", "Radar Systems Analysis and Design", RAD, GR, "", vt_g),
    ("ECE 5654", "Digital Communications II: Advanced Theory and Analysis", CT, GR, "", vt_g),
    ("ECE 5660", "Spread Spectrum Communications", WC, GR, "", vt_g),
    ("ECE 5664", "Cellular Communication Systems", WC, GR, "", vt_g),
    ("ECE 5674", "Software Radios: Modern Radio Engineering", SDR, GR, "", vt_g),
    ("ECE 5684", "Error Control Coding", CT, GR, "", vt_g),
    ("ECE 6115 / 6116", "Antenna Theory and Design I / II", RF, GR, "", vt_g),
    ("ECE 6604", "Advanced Topics in Communications", WC, GR, "", vt_g),
    ("ECE 6634", "Multi-Channel Communications", WC, GR, "", vt_g),
])

# ---------------- WPI ----------------
wpi = "https://www.wpi.edu/academics/calendar-courses/course-descriptions/17856/electrical-computer-engineering"
add("WPI", wpi, [
    ("ECE 2305", "Introduction to Communications and Networks", WC, UG),
    ("ECE 2312", "Discrete-Time Signal and System Analysis", SP, UG),
    ("ECE 3113", "Introduction to RF Circuit Design", RF, UG),
    ("ECE 3308", "Introduction to Wireless Networks", NET, UG),
    ("ECE 3311", "Principles of Communication Systems", WC, UG),
    ("ECE 4305", "Software-Defined Radio Systems and Analysis", SDR, UG),
    ("ECE 4703", "Real-Time Digital Signal Processing", SP, UG),
    ("ECE 502", "Analysis of Probabilistic Signals and Systems", SP, GR),
    ("ECE 503", "Digital Signal Processing", SP, GR),
    ("ECE 514", "Fundamentals of RF and MW Engineering", RF, GR),
    ("ECE 5105", "Introduction to Antenna Design", RF, GR),
    ("ECE 5307", "Indoor Geolocation Science and Technology", WC, GR, "Also listed as Wireless Access and Localization"),
    ("ECE 531", "Principles of Detection and Estimation Theory", SP, GR),
    ("ECE 5311", "Information Theory and Coding", CT, GR),
    ("ECE 5312", "Modern Digital Communications", CT, GR),
    ("ECE 538", "Wireless Technologies and Applications", NET, GR),
    ("ECE 539", "Selected Topics in Communication Theory and Signal Processing", CT, GR),
])

# write CSV
with open("/home/claude/courses.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["School", "Course #", "Title", "Category", "Level", "Notes", "Source"])
    for r in rows:
        w.writerow(r)

# summary sheet
from collections import Counter, defaultdict
cats = [SDR, WC, CT, RF, RAD, SP, NET]
by = defaultdict(Counter)
for r in rows:
    by[r[0]][r[3]] += 1
with open("/home/claude/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["School", "Total"] + cats)
    for s in sorted(by):
        w.writerow([s, sum(by[s].values())] + [by[s][c] for c in cats])
print(len(rows), "rows;", len(by), "schools")
for s in sorted(by):
    print(s, sum(by[s].values()), by[s][SDR])
