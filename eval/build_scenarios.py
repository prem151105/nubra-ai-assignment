"""Source of truth for eval/scenarios.jsonl (run: python eval/build_scenarios.py).

Each scenario lists the key points a correct answer must contain. Every key point
was checked by hand against the page given in its ``source`` field.

key point fields
  kind      plan | not_allowed | open_question  (where in the answer it should appear)
  text      the point, as a grader would phrase it (used by the LLM judge)
  keywords  fallback offline matcher: list of groups; every group must match, any term in a group
  source    "<doc prefix> p<page>" where a human can check the point
required_citations
  documents a correct answer must cite (by file-name prefix); "any_of" lists alternatives.
avoid_as_current
  superseded documents that must not be the only support for a claim (amended/replaced cases).
"""
import json
from pathlib import Path

D = {
    "01": "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
    "02": "02_SEBI_2025-09-30_Glide-Path.pdf",
    "03": "03_NSE_2025-05-05_Implementation-Standards.pdf",
    "05": "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf",
    "06": "06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx",
    "07": "07_NSE_2025-07-22_Annexure-9_Client-Terms.docx",
    "08": "08_NSE_2025-09-19_Corrigendum.pdf",
    "09": "09_NSE_2025-11-03_Retail-Algo-FAQ.pdf",
    "10": "10_NSE_2025-04-29_Trading-Software-Circular.pdf",
    "11": "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
    "12": "12_NSE_2026-11-20_Static-IP-Undertaking.pdf",
    "13": "13_SEBI_RA-Regulations_as-of-2025-11-25.pdf",
    "14": "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf",
    "15": "15_SEBI_2026-02-06_RA-Master-Circular.pdf",
    "16": "16_SEBI_2026-06_Trading-Software-and-2FA.pdf",
}


def kp(kind, text, keywords, source):
    return {"kind": kind, "text": text, "keywords": keywords, "source": source}


def cite(*prefixes):
    return {"any_of": [D[p] for p in prefixes]}


S = []

# ---------------------------------------------------------------- plan scenarios
S.append(dict(
    id="s01", category=["plan"],
    scenario="A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?",
    key_points=[
        kp("plan", "Clients must give a static IP that the broker whitelists and maps to a unique client-specific API key; no open APIs.", [["static ip"], ["api key"]], "03 p2; 01 p3"),
        kp("plan", "Client algos up to 10 orders per second need no separate algo registration; above 10 OPS the client must register the algo with the exchange through the broker.", [["10", "threshold"], ["regist"]], "03 p3"),
        kp("plan", "Orders below the threshold are still tagged as algo orders (generic algo ID) and run through a predefined API key.", [["tag", "algo id", "99999", "generic"]], "03 p3; 05 p10"),
        kp("plan", "Access must use OAuth-based authentication and two-factor authentication.", [["oauth", "two factor", "two-factor", "2fa"]], "01 p3; 03 p6"),
        kp("plan", "Take the tech-savvy client undertaking (develops own algos; no recourse to exchange grievance mechanism for algo-logic losses).", [["undertaking"]], "12 p2"),
        kp("plan", "Broker must run all API orders through its RMS / pre-trade risk checks and remains responsible for the orders.", [["risk", "rms"]], "03 p3; 05 p12-14"),
        kp("plan", "API sessions must be logged out daily before the next trading day.", [["log", "session"]], "03 p2"),
    ],
    required_citations=[cite("03", "11"), cite("01"), cite("12")],
))

S.append(dict(
    id="s02", category=["plan", "not_allowed"],
    scenario="A research analyst wants to sell a strategy whose logic is hidden from subscribers and that places orders for them automatically, through several brokers. How can this be done compliantly?",
    key_points=[
        kp("plan", "A hidden-logic strategy is a black box algo; the provider must be registered with SEBI as a Research Analyst and keep a detailed research report per algo.", [["black box", "blackbox", "black-box"], ["research analyst", "research report"]], "01 p5; 05 p3"),
        kp("plan", "The RA must become an exchange-empanelled algo provider before offering a black box algo.", [["empanel"]], "09 p2; 01 p3-4"),
        kp("plan", "Each broker registers the algo with the exchange; the exchange-issued algo ID can be operationalised through other brokers by quoting it in their applications.", [["algo id", "regist"]], "05 p10 (8.2.2)"),
        kp("plan", "The algo must run on each broker's servers, not the provider's own infrastructure.", [["server"]], "05 p14 (para 14); 09 p2"),
        kp("plan", "Any change in logic requires fresh registration as a new algo; registered black box algos cannot be modified.", [["fresh", "new algo", "re-regist", "reregist"]], "01 p5-6; 05 p11 (9.9)"),
        kp("plan", "Broker deals only with empanelled providers, does due diligence, informs the exchange of the arrangement; charges must be fully disclosed.", [["due diligence", "disclos", "inform"]], "03 p4-5; 05 p12"),
    ],
    required_citations=[cite("01"), cite("05", "09")],
))

S.append(dict(
    id="s03", category=["plan"],
    scenario="A new fintech company wants to become an algo provider for retail clients of NSE brokers. What does it need to get empanelled and how long does it take?",
    key_points=[
        kp("plan", "Apply to the exchange in the specified format with the empanelment undertaking (Annexure 1), criteria (Annexure 2) and application (Annexure 3).", [["undertaking", "annexure", "application"]], "05 p5 (6.2)"),
        kp("plan", "Proprietor / one director / one partner needs 2 years of securities market experience.", [["2 year", "two year"]], "05 p5 (6.2.4); 06"),
        kp("plan", "ISO 27001:2022 is required, but empanelment can be provisional with ISO certification completed within 3 months (corrigendum).", [["iso"], ["3 month", "three month", "provisional"]], "08 p2 (4.1)"),
        kp("plan", "Half-yearly VAPT reports with closure report from a CERT-In empanelled auditor, and a self-declaration of cyber incidents in the last 3 years.", [["vapt"]], "08 p2 (4.2); 09 p2"),
        kp("plan", "Exchange TAT for empanelment is T+30 working days from a complete application.", [["30"]], "05 p4 (5.1)"),
        kp("plan", "Empanelment is separate from registering each algo/product, which has its own process (T+10 working days, T+7 for execution algos).", [["regist"]], "05 p5 (6.2.5); 05 p4 (5.2)"),
    ],
    required_citations=[cite("05"), cite("08")],
))

S.append(dict(
    id="s04", category=["plan"],
    scenario="A broker has built an in-house TWAP execution algo and wants to offer it to its retail clients through its mobile app. What are the steps?",
    key_points=[
        kp("plan", "Register each broker-built algo with the exchange and obtain an exchange algo ID; client orders carry that ID.", [["regist"], ["algo id", "id"]], "03 p4 (D.1-2)"),
        kp("plan", "TWAP is a white box / execution algo; execution algos get the faster T+7 working day TAT.", [["white box", "whitebox", "execution"]], "05 p3, p4 (5.2.2)"),
        kp("plan", "Submit auditor report (Annexure 6), auditor certificate (Annexure 7), strategy write-up and RMS write-up.", [["auditor", "write-up", "writeup"]], "05 p10 (8.2.5.2)"),
        kp("plan", "Registered retail algos must take part in mock/simulation sessions every month.", [["mock", "simulation"]], "05 p15 (12.1); 11 p21"),
        kp("plan", "Logic changes must be reported to the exchange and approvals updated (re-registration triggers include logic, version, segment, URL changes).", [["change"]], "03 p4 (D.3); 05 p11 (9)"),
        kp("plan", "Algo orders cannot be market orders; pre-trade risk checks apply.", [["market order"]], "11 p40 (8.1.12); 05 p13"),
    ],
    required_citations=[cite("03", "11"), cite("05")],
))

S.append(dict(
    id="s05", category=["plan"],
    scenario="A husband and wife, both tech-savvy retail investors with their own Python algo, want to use the same static IP and the same algo from home. Is this allowed and what do they need?",
    key_points=[
        kp("plan", "A static IP can be shared between clients of the same family (self, spouse, dependent children, dependent parents).", [["family"], ["spouse", "share"]], "03 p2 (A.7); 01 p2"),
        kp("plan", "The client must request sharing in writing / registered email / 2FA-validated request to the broker.", [["request", "email", "written"]], "03 p2 (A.7)"),
        kp("plan", "A registered client algo may be used for the client's family but not other investors.", [["family"]], "01 p2"),
        kp("plan", "Static IP can be changed at most once per calendar week.", [["week"]], "03 p2 (A.6)"),
        kp("plan", "Broker takes the tech-savvy undertaking from each client.", [["undertaking"]], "12 p2"),
    ],
    required_citations=[cite("03", "11"), cite("01", "12")],
))

S.append(dict(
    id="s06", category=["plan"],
    scenario="A broker wants to share brokerage with an empanelled algo provider that brings it retail clients, and also charge clients an API subscription fee. Is this permitted and on what conditions?",
    key_points=[
        kp("plan", "Brokers and algo providers may share subscription charges and brokerage collected from the client.", [["shar"]], "01 p4 (III d); 05 p12 (10.25)"),
        kp("plan", "All charges must be prominently and completely disclosed to the client.", [["disclos"]], "01 p4; 05 p12"),
        kp("plan", "The broker must ensure the arrangement creates no conflict of interest.", [["conflict"]], "01 p4"),
        kp("plan", "The broker must inform the exchanges of the commercial/technical arrangement and of its termination.", [["inform", "notify"]], "03 p5 (E.4)"),
        kp("plan", "API fees may be charged over and above brokerage, including recovery of exchange algo-registration charges.", [["over and above", "above", "fee"]], "03 p6 (J.2)"),
    ],
    required_citations=[cite("01", "05"), cite("03", "11")],
))

S.append(dict(
    id="s07", category=["plan"],
    scenario="A broker is building the server infrastructure that will route retail API and algo provider orders to NSE. What technical and record-keeping requirements apply?",
    key_points=[
        kp("plan", "Broker's server routing API/algo provider orders must be located in India; all API orders route through the member's trading system.", [["india"]], "05 p11 (10.2)"),
        kp("plan", "Sound audit trail identifying the actual user for all API orders, retained for at least 5 years.", [["audit trail"], ["5 year", "five year"]], "05 p11 (10.3); 03 p5"),
        kp("plan", "Client trades must not be crossed internally; all orders go to the market.", [["cross"]], "05 p11 (10.1)"),
        kp("plan", "Periodic system audit of the API/algo systems with certificate to the exchange; cyber security, VAPT rules apply.", [["system audit", "audit"]], "05 p12 (10.11); 05 p14 (15)"),
        kp("plan", "Algos (including vendor algos) are hosted on the broker's servers; client data must not flow beyond them.", [["server"]], "05 p14 (14)"),
    ],
    required_citations=[cite("05")],
))

S.append(dict(
    id="s08", category=["plan"],
    scenario="An empanelled algo provider wants to change the login/password policy and the URL of its white box algo platform after registration. What must happen?",
    key_points=[
        kp("plan", "Changes in login/password policy and in the URL are triggers for re-registration of the algo by the trading member.", [["re-regist", "reregist", "regist"]], "05 p11 (9.6, 9.7)"),
        kp("plan", "The broker must seek exchange approval for any modification to approved algos.", [["approv"]], "01 p3 (II b); 05 p12 (10.22)"),
        kp("plan", "Supporting documents such as change description / no change letter accompany modification requests.", [["change description", "no change", "document"]], "05 p15-16 (16)"),
    ],
    required_citations=[cite("05")],
))

# ---------------------------------------------------------------- not allowed
S.append(dict(
    id="s09", category=["not_allowed"],
    scenario="A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key. Is this possible, and if not, what is the nearest compliant setup?",
    key_points=[
        kp("not_allowed", "One shared API key for many users is not allowed: access only through unique vendor-client specific API keys with whitelisted static IP; no open APIs.", [["api key"], ["unique", "client specific", "client-specific", "shared"]], "01 p3; 03 p6 (I.e)"),
        kp("plan", "The fintech must be empanelled with the exchange as an algo provider and act as the broker's agent; the broker is principal.", [["empanel"], ["agent", "principal", "broker"]], "01 p2-4; 05 p4 (3)"),
        kp("plan", "Its algos must be registered with the exchange through the broker and orders tagged with the exchange algo ID.", [["regist"], ["tag", "algo id"]], "03 p4 (E.2); 01 p3"),
        kp("plan", "Algos run on the broker's servers; broker does due diligence and handles complaints.", [["server", "due diligence", "complaint", "grievance"]], "05 p12, p14"),
        kp("not_allowed", "If any algo is black box, the provider must additionally be a SEBI-registered research analyst.", [["research analyst", "black box", "blackbox"]], "01 p5; 05 p3 (2.7)"),
    ],
    required_citations=[cite("01"), cite("03", "05", "11")],
))

S.append(dict(
    id="s10", category=["not_allowed"],
    scenario="A tech-savvy retail investor has a registered algo and wants to rent it out to friends and colleagues for a monthly fee, running it on their accounts.",
    key_points=[
        kp("not_allowed", "A client-developed registered algo may be used only for the investor's family (self, spouse, dependent children, dependent parents), not for other investors.", [["family"], ["not", "only"]], "01 p2 (I c)"),
        kp("not_allowed", "API facility may be used only for the client's own trades, not on behalf of any other person.", [["own", "behalf"]], "07 p1"),
        kp("plan", "Nearest compliant route: offer the strategy through an exchange-empanelled algo provider with the algo registered via brokers (and RA registration if black box).", [["empanel", "algo provider"]], "01 p3-5"),
        kp("plan", "Charging fees for research/recommendations generally requires SEBI research analyst registration.", [["research analyst"]], "14 p5 (2(u)); 14 p7 (3)"),
    ],
    required_citations=[cite("01"), cite("07", "14", "05")],
))

S.append(dict(
    id="s11", category=["not_allowed"],
    scenario="An empanelled algo provider wants to give each of its ordinary (non-programmer) retail users a dedicated static IP so their orders look like they come from tech-savvy clients.",
    key_points=[
        kp("not_allowed", "Static IP is only for tech-savvy retail investors who develop their own algos; providers and brokers must not give static IPs to other retail clients.", [["static ip"], ["tech savvy", "tech-savvy"]], "12 p1-2"),
        kp("not_allowed", "Misclassification is a violation; the provider's empanelment may be suspended or revoked; brokers face per-client penalties (Rs 5,000, max Rs 1 lakh, escalating).", [["suspend", "revok", "penalt"]], "12 p2"),
        kp("plan", "Compliant setup: vendor algos are hosted on the broker's servers; the static IP is the broker's/vendor's, and client static IP is not needed for retail users coming through vendors.", [["server", "broker"]], "09 p2-3 (Q3, Q10); 03 p2 (A.5)"),
    ],
    required_citations=[cite("12")],
))

S.append(dict(
    id="s12", category=["not_allowed"],
    scenario="Our retail algo should send market orders on NSE equity and IOC market orders in the commodity segment to make sure we always get filled. Is that fine?",
    key_points=[
        kp("not_allowed", "Algo orders with order type market order are not permitted.", [["market order"]], "11 p40 (8.1.12); 09 p3"),
        kp("not_allowed", "IOC and market orders are not allowed for algos in the commodity segment.", [["ioc", "immediate or cancel"]], "11 p40 (8.2.1); 05 p14 (11.4.6)"),
        kp("plan", "Use limit orders with market price protection (pre-set percentage of LTP accompanied by a limit price).", [["limit"]], "05 p13 (row 5)"),
    ],
    required_citations=[cite("11", "05", "09")],
    avoid_as_current=[D["10"]],
))

S.append(dict(
    id="s13", category=["not_allowed"],
    scenario="A broker wants to match buy and sell orders of its own API clients internally and only send the net position to the exchange, to save costs.",
    key_points=[
        kp("not_allowed", "Members providing API/algo facility must not cross trades of their clients; all orders must be offered to the market.", [["cross"]], "05 p11 (10.1)"),
        kp("plan", "All API orders must be routed to the exchange through the member's trading system, with full audit trail.", [["exchange", "audit"]], "05 p11 (10.2-10.3)"),
    ],
    required_citations=[cite("05", "11")],
))

S.append(dict(
    id="s14", category=["not_allowed"],
    scenario="An algo provider wants to host black box algos created by five different SEBI-registered research analysts on its own cloud and offer them to retail clients of several brokers.",
    key_points=[
        kp("not_allowed", "An algo provider cannot host black box algos of multiple third-party RAs.", [["third", "multiple", "not possible"]], "09 p2 (Q4)"),
        kp("not_allowed", "Algos must run on the trading member's servers, not the provider's own cloud.", [["server"]], "05 p14 (14); 09 p2"),
        kp("plan", "Each RA who wants to offer a black box algo must itself become an empanelled algo provider (and stay RA-registered).", [["empanel", "algo provider"]], "09 p2 (Q4); 01 p5"),
    ],
    required_citations=[cite("09"), cite("05", "01")],
))

S.append(dict(
    id="s15", category=["not_allowed"],
    scenario="We registered a black box momentum algo last month. We now want to tweak its entry logic and keep the same algo ID so subscribers are not disrupted.",
    key_points=[
        kp("not_allowed", "No modification is allowed for registered black box algos; a logic change requires fresh registration as a new algo.", [["fresh", "new algo", "no modification"]], "05 p11 (9.9); 01 p5-6"),
        kp("plan", "Maintain a detailed research report for the new algo and confirm it to the exchange.", [["research report"]], "01 p5-6; 05 p14 (13.1.2)"),
    ],
    required_citations=[cite("05", "01")],
))

# ---------------------------------------------------------------- unsettled
S.append(dict(
    id="s16", category=["unsettled"],
    scenario="An algo provider wants to charge retail users 2% of profits as a performance fee for its white box algo. Is there a cap on what it can charge?",
    key_points=[
        kp("open_question", "The documents set no cap or structure for algo provider fees; they only require prominent, complete disclosure and no conflict of interest.", [["no cap", "not specif", "do not", "does not", "silent", "not set", "not address", "unclear", "no limit"]], "01 p4; 05 p12"),
        kp("plan", "Charges must be prominently and completely disclosed to the client.", [["disclos"]], "01 p4; 05 p12 (10.25)"),
    ],
    required_citations=[cite("01", "05")],
))

S.append(dict(
    id="s17", category=["unsettled"],
    scenario="Our white box algo uses a machine-learning model that we retrain every week on new market data; the code does not change, only the model weights. Do we need to re-register it each week?",
    key_points=[
        kp("open_question", "The documents list re-registration triggers (change in logic, OMS/RMS code change, version, etc.) but do not say whether retraining model weights without code change counts as a logic change.", [["weight", "retrain", "machine", "ml", "model"]], "05 p11 (9)"),
        kp("plan", "Any change in logic governing the algo requires re-registration; OMS/RMS changes only if they change the algo's code.", [["logic"]], "05 p11 (9.1-9.2)"),
    ],
    required_citations=[cite("05")],
))

S.append(dict(
    id="s18", category=["unsettled"],
    scenario="A broker wants to let its retail clients run algos on US stocks and on crypto exchanges through the same API platform. What rules apply?",
    key_points=[
        kp("open_question", "The provided SEBI/NSE documents cover algo trading on Indian exchanges and do not address foreign stocks or crypto exchanges.", [["crypto", "foreign", "us stock", "overseas", "international"]], "corpus scope"),
    ],
    required_citations=[],
))

S.append(dict(
    id="s19", category=["unsettled"],
    scenario="A social trading app wants followers' broker accounts to automatically copy every trade a popular trader makes. How is this treated under the algo framework?",
    key_points=[
        kp("open_question", "The documents do not explicitly address copy/mirror trading; whether it is an algo, research or advisory activity is not settled.", [["copy", "mirror"]], "corpus scope"),
        kp("plan", "Automated orders generated by execution logic are algo orders: they must come through an empanelled algo provider/broker API with registration and tagging.", [["algo"], ["regist", "empanel"]], "01 p1, p3; 05 p3 (2.8)"),
    ],
    required_citations=[cite("01", "05", "03")],
))

# ---------------------------------------------------------------- amended / replaced
S.append(dict(
    id="s20", category=["amended", "plan"],
    scenario="A research analyst serves only mutual funds and insurance companies. Must it keep call recordings of its conversations with these clients?",
    key_points=[
        kp("plan", "Under the RA Regulations as amended (2026 amendment, w.e.f. 9 Nov 2026), maintaining call recordings with institutional investor clients is not mandatory.", [["institutional"], ["not mandatory", "not be mandatory", "optional", "no longer"]], "14 p21 (25(1)(vii))"),
        kp("plan", "The answer relies on the regulations as of 10 Oct 2026, which replace the earlier consolidation (as of 25 Nov 2025) that required call recordings with all clients.", [["2026", "amend"]], "14 p1, p21; 13 p21"),
        kp("plan", "Other records (emails, KYC, client list, terms and consent) must still be kept for at least five years.", [["record"]], "14 p21 (25)"),
    ],
    required_citations=[cite("14")],
    avoid_as_current=[D["13"]],
))

S.append(dict(
    id="s21", category=["amended", "plan"],
    scenario="An algo provider applying for NSE empanelment does not yet have ISO 27001 certification. Can it still be empanelled?",
    key_points=[
        kp("plan", "Yes, provisionally: the corrigendum makes empanelment provisional subject to completing ISO 27001:2022 certification within 3 months of empanelment.", [["provisional"], ["3 month", "three month"]], "08 p2 (4.1)"),
        kp("plan", "The corrigendum (Sept 2025) amends the original Annexure 2 criteria, which listed ISO, CMM and SOC certifications.", [["corrigendum", "amend", "revis"]], "08 p1-2; 06"),
        kp("plan", "Half-yearly VAPT with closure report from a CERT-In empanelled auditor is still required.", [["vapt"]], "08 p2 (4.2)"),
    ],
    required_citations=[cite("08")],
))

S.append(dict(
    id="s22", category=["amended"],
    scenario="Which NSE consolidated circular currently governs the Non-NEAT Frontend (NNF) facility and the algo order rules, and is NSE/MSD/67753 of April 2025 still the reference?",
    key_points=[
        kp("plan", "The consolidated circular NSE/INVG/73992 of 30 April 2026 replaces the earlier consolidated circular NSE/MSD/67753 of 29 April 2025.", [["73992", "april 30, 2026", "2026"], ["replac", "supersed"]], "11 p1"),
    ],
    required_citations=[cite("11")],
    avoid_as_current=[D["10"]],
))

S.append(dict(
    id="s23", category=["amended", "plan"],
    scenario="A small broker was not ready on 1 October 2025 for the retail algo framework. From when does the framework fully apply to it and what happened if it missed the milestones?",
    key_points=[
        kp("plan", "The framework (with implementation standards and operational modalities) applies to all stock brokers from 1 April 2026.", [["april 1, 2026", "1 april 2026", "april 01, 2026", "01.04.2026", "april 2026"]], "02 p2 (8)"),
        kp("plan", "Glide-path milestones: apply for registration by 31 Oct 2025, complete registration by 30 Nov 2025, take part in a mock session by 3 Jan 2026.", [["october", "november", "mock"]], "02 p2 (4)"),
        kp("plan", "Brokers missing the milestones are barred from onboarding new retail clients for API algo trading from 5 Jan 2026.", [["barred", "onboard"]], "02 p2 (5)"),
        kp("plan", "This extends the original effective date of 1 August 2025 in the February 2025 circular.", [["august", "extend"]], "01 p6 (7b); 02 p1"),
    ],
    required_citations=[cite("02")],
))

out = Path(__file__).with_name("scenarios.jsonl")
with out.open("w", encoding="utf-8") as f:
    for s in S:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
cats = {}
for s in S:
    for c in s["category"]:
        cats[c] = cats.get(c, 0) + 1
print(f"wrote {len(S)} scenarios to {out}: {cats}")
