"""Answer questions about customers.

Embeddings are poor at numbers ("income above 120k") and cannot count, so a question is
first turned into exact filters. The filters run on the customer table, every count and
average is computed from it, and vector search only decides which matching profiles to
show first, or finds the closest profiles when nothing in the question maps to a filter.
"""
import difflib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .search import FaissIndex, embed, profile_texts

NUM = r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s?(k|m|%|percent)?\b%?"
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())} | {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
CITY_ALIASES = {"nyc": "new york", "manhattan": "new york", "new yorkers": "new york", "sf": "san francisco",
                "bay area": "san francisco", "chi-town": "chicago", "chicagoans": "chicago", "bostonians": "boston",
                "la": "los angeles", "philly": "philadelphia", "atl": "atlanta"}
NOT = r"(?:\bnot\b|n't\b|\bexcept(?: for)?\b|\bexcluding\b|\bother than\b|\bwithout\b|\bisnt\b|\barent\b)"
# Used to correct typos, and to tell the user which words had no effect.
VOCAB = set("""credit score income salary risk churn customers customer transactions purchases average spending
online electronics groceries grocery travel restaurants restaurant entertainment health fuel category segment
lapsed medium young seniors senior wealthy loyal younger older between under over above below more less least
leaving leave danger fico earning earners making drop dropped fallen growing increased spenders""".split())
BEFORE = [
    (r"(?:more than|better than|north of|upwards of|greater than|higher than|older than|above|over|exceeding|exceeds?|past|beyond|by more than|>)", ">"),
    (r"(?:at least|no less than|minimum(?: of)?|from|>=)", ">="),
    (r"(?:less than|worse than|south of|fewer than|lower than|younger than|smaller than|below|under|<)", "<"),
    (r"(?:at most|no more than|up to|maximum(?: of)?|<=)", "<="),
]
AFTER = [(r"(?:or|and) (?:more|older|above|over|higher|up|greater)|\+|plus\b", ">="),
         (r"(?:or|and) (?:less|younger|below|under|lower|fewer)", "<=")]

LABEL = {"age": "age", "income": "income", "credit_score": "credit score", "total_spend": "total spend",
         "avg_ticket": "average purchase", "txn_count": "transactions", "recency_days": "days since last purchase",
         "tenure_days": "days as a customer", "online_share": "online share", "spend_change": "recent spend change",
         "churn_prob": "churn risk", "spend_recent": "recent spend", "spend_at_risk": "spend at risk",
         "city": "city", "segment": "segment", "top_category": "top category", "risk_band": "risk"}
MONEY = {"income", "total_spend", "avg_ticket", "spend_recent", "spend_at_risk"}
SHARE = {"online_share", "spend_change", "churn_prob"}

CATEGORY_WORDS = {   # everyday words for common categories; other names are matched by embedding
    "travel": "travel travels jet setters jetsetters vacation vacations airline airlines traveller travellers traveler travelers travelling traveling flyers flights hotels trips",
    "restaurants": "restaurant restaurants dining foodies foodie eat eats eating takeout",
    "groceries": "grocery groceries supermarket",
    "electronics": "electronics electronic gadgets gadget tech devices",
    "entertainment": "entertainment movie movies concert concerts cinema streaming games",
    "health": "health wellness pharmacy medical fitness gym doctor",
    "home": "furniture diy decorating homebodies renovation",
    "fuel": "fuel gas gasoline petrol drivers",
}
STOP = set("""a an and are as at be been but by buy buys buying can client clients could customer customers do does for
from find give had has have high how i in is it like likes low lot many me money more most mostly much my of on or our
people person purchase purchases rank risk shop shopper shoppers show spend spenders spending spends than that the
their them there they to top us we were what where which who whose will with would you account accounts anyone list
main category based all time get got mean please tell about segment segments average total number count one ones
transactions transaction using use make makes help need best worst good bad any not these those this some want kind
type look looking data user users group groups profile profiles month months day days week weeks year years last""".split())


# Words that ask for a condition on a column. If the question has one and no filter came of it, say so.
IMPLIES = {
    "risk_band": r"churn|leav|quit|cancel|^los[et]|stopp|danger|risk|slip|bail|defect|lapsed|former|inactive|^active|drift",
    "age": r"^young|^senior|elder|^older|retire|^aged",
    "income": r"income|^earn|wealth|affluent|^rich|salary",
    "total_spend": r"spender|valuable|value",
    "credit_score": r"credit|score|fico",
    "tenure_days": r"loyal|^joined|^newest|^new$",
    "online_share": r"online|offline",
    "spend_change": r"grow|increas|dropp|fall|^fell|declin|decreas|shrink|rising",
}
NEUTRAL = re.compile(
    r"^(?:high|highest|medium|moderate|low|lowest|good|strong|healthy|excellent|poor|weak|long|standing|store|stores|"
    r"rarely|seldom|never|hardly|average|typical|typically|total|share|percent|percentage|proportion|between|than|"
    r"under|over|above|below|month|week|year|bought|likely|unlikely|except|excluding|other|without|haven|live|"
    r"living|lives|cities|figure|quiet|folks|thousand|hundred|million|made|been|going|across|each|also|just|"
    r"both|either|revenue|order|orders|payment|payments|basket|deep|pockets|setters|further|every|everyone|"
    r"everything|largest|biggest|smallest|fewer|fewest|more|less|least|much|risky|anyone|currently|recent|recently|"
    r"lately|make|making|makes|stuff|based|into|might|only|back|away|gone|something|somethings|spent|dollars|overall|place|shopped|"
    r"small|worse|better|rating|heavily|aren|whos|middle|buyers|fans|love|loves|regulars|goers|improvement|north|south|"
    r"york|francisco|angeles|please|could|should|target|right|mostly|really|still|ever|once|since|when|while|they|hello|thanks)$")


@dataclass
class Filter:
    column: str
    op: str
    value: object

    def mask(self, df):
        s, v = df[self.column], self.value
        return {">": lambda: s > v, ">=": lambda: s >= v, "<": lambda: s < v, "<=": lambda: s <= v,
                "between": lambda: s.between(*v), "in": lambda: s.isin(v),
                "not in": lambda: s.notna() & ~s.isin(v)}[self.op]().fillna(False).astype(bool)

    def _fmt(self, v):
        if self.column in MONEY:
            return f"${v:,.0f}"
        return f"{v:.0%}" if self.column in SHARE else f"{v:,.0f}"

    def __str__(self):
        name = LABEL.get(self.column, self.column)
        if self.op in ("in", "not in"):
            return f"{name} {'is' if self.op == 'in' else 'is not'} {' or '.join(map(str, self.value))}"
        if self.op == "between":
            if self.value[0] == self.value[1]:
                return f"{name} {self._fmt(self.value[0])}"
            return f"{name} {self._fmt(self.value[0])} to {self._fmt(self.value[1])}"
        return f"{name} {self.op} {self._fmt(self.value)}"


@dataclass
class Question:
    filters: list = field(default_factory=list)
    intent: str = "list"              # list | count | average | total | breakdown | customer
    measure: str | None = None
    group: str | None = None
    sort: tuple | None = None         # (column, ascending)
    limit: int = 10
    unused: list = field(default_factory=list)   # numbers in the question that no filter used
    customer_ids: list = field(default_factory=list)


@dataclass
class Answer:
    text: str
    question: Question
    matched: int
    table: pd.DataFrame               # the rows shown
    all_rows: pd.DataFrame            # every matching customer, for export
    facts: list
    semantic: bool = False


def _number(raw, unit):
    v = float(raw.replace(",", ""))
    return v * {"k": 1e3, "m": 1e6}.get(unit or "", 1), unit in ("%", "percent")


class Assistant:
    def __init__(self, customers, vectors=None):
        self.df = customers.reset_index(drop=True)
        self.texts = profile_texts(self.df)
        self.vectors = embed(self.texts) if vectors is None else vectors
        self.index = FaissIndex(self.vectors)
        self.ids = {str(i).lower(): str(i) for i in self.df.customer_id}
        self.cities = sorted(self.df.city.dropna().astype(str).unique(), key=len, reverse=True)
        self._city_names = {c.lower() for c in self.cities}
        self.segments = sorted(self.df.segment.dropna().unique(), key=len, reverse=True)
        self.categories = [c for c in self.df.top_category.unique() if c not in ("none", "uncategorised", "other")]
        self.category_vectors = embed(self.categories) if self.categories else None
        self.q = self.df[["total_spend", "income", "tenure_days"]].astype(float).quantile([.25, .75])

    # ---- understanding the question -------------------------------------------------

    def _field(self, before, after, value, percent):
        """Which column does this number belong to? The nearest cue wins, units first."""
        near = after[:28]
        if percent:
            if re.search(r"online", before + near):
                return "online_share"
            if re.search(r"churn|risk", before + near):
                return "churn_prob"
            return "spend_change"
        if re.match(r"\s*(?:or (?:more|fewer|less) )?(transactions?|purchases?|orders?|payments?)\b", near):
            return "txn_count"
        if re.match(r"\s*(days?|weeks?|months?|years?)\b(?! old)", near):
            if re.search(r"join\w*|signed up|opened|with us|became|member|customers? (?:for|since)", before + near):
                return "tenure_days"
            if not re.match(r"\s*years?\b", near) or re.search(r"last|past|ago|since|n't|not", before + near):
                return "recency_days"
        cues = [("credit_score", r"credit|fico|\bscore"), ("income", r"income|earn\w*|mak(?:e|ing)|salary|paid"),
                ("avg_ticket", r"(?:average|avg|typical(?:ly)?) (?:purchase|transaction|order|ticket|basket|spend)|basket|(?:per|a|an|each) (?:purchase|transaction|order|visit)"),
                ("total_spend", r"spen[dt]\w*|total|worth"), ("age", r"\bage[ds]?\b|years? old|older|younger")]
        plausible = {"credit_score": 300 <= value <= 850, "income": value >= 1000, "age": 13 <= value <= 110}
        cues = [(col, rx) for col, rx in cues if plausible.get(col, True)]
        if re.match(r"\s*(?:per|a|an|each) (?:purchase|transaction|order|visit)", near):
            return "avg_ticket"
        best = [(m.end(), col) for col, rx in cues for m in re.finditer(rx, before)]
        if best:
            col = max(best)[1]
            if col == "total_spend" and 15 <= value <= 100 and "$" not in before[-4:]:
                return "age"
            return col
        for col, rx in cues:
            if re.search(rx, near):
                return col
        return "age" if 13 <= value <= 110 else None

    def _numbers(self, t):
        """Pull out every numeric condition. Returns (filters, text with those parts blanked)."""
        out, spans = [], []
        rx_between = rf"(?:between |from |aged? )?{NUM}\s?(?:and|to|-|–)\s?{NUM}"
        found = []
        for m in re.finditer(rx_between, t):
            a, pa = _number(m[1], m[2] or (m[4] if m[4] in ("k", "m") else None))
            b, pb = _number(m[3], m[4])
            if a < b:
                found.append((m.start(), m.end(), "between", (a, b), pa or pb))
        taken = lambda i: any(s <= i < e for s, e, *_ in found)
        for m in re.finditer(r"\b([3-8])00s\b", t):
            found.append((m.start(), m.end(), "between", (int(m[1]) * 100, int(m[1]) * 100 + 99), False))
        for m in re.finditer(r"\b(?:in (?:their|his|her) )?(\d)0s\b", t):
            if re.search(r"(?:under|below|over|above)[ -]$", t[:m.start()]):   # "under-30s"
                continue
            found.append((m.start(), m.end(), "decade", int(m[1]) * 10, False))
        for m in re.finditer(NUM, t):
            if taken(m.start(1)):
                continue
            v, pct = _number(m[1], m[2])
            pct = pct or "%" in m[0]
            start, end, op = m.start(), m.end(), None
            lead = t[:m.start()]
            for rx, o in BEFORE:
                b = re.search(rx + r"[\s-]*$", lead)
                if b:
                    op, start = o, b.start()
                    break
            tail = re.match(r"\s*(?:years? old |percent |% )?(?:" + "|".join(f"({rx})" for rx, _ in AFTER) + ")", t[m.end():])
            if tail:
                op = AFTER[0][1] if tail[1] else AFTER[1][1]
                end = m.end() + tail.end()
            window = re.search(r"\b(?:(?:in|within|during|for|since) (?:the )?(?:last|past)|in|for|within)\s*$", lead) \
                and re.match(r"\s*(?:days?|weeks?|months?|years?)\b", t[m.end():])
            if not op and window:   # "bought in the last 30 days" / "haven't bought in the last 30 days"
                op = ">" if re.search(r"n't|\bnot\b|\bno\b|without|never", lead) else "<="
            if not op and re.search(r"\b(?:aged?|who are|exactly)\s*$", lead) and 15 <= v <= 110:
                op, v = "between", (v, v)
            if op:
                found.append((start, end, op, v, pct))
        found.sort()
        for i, (s, e, op, v, pct) in enumerate(found):
            before = t[found[i - 1][1] if i else 0:s]
            after = t[e:found[i + 1][0] if i + 1 < len(found) else len(t)]
            if op == "decade":
                out.append(Filter("age", "between", (v, v + 9)))
                spans.append((s, e))
                continue
            first = v[0] if op == "between" else v
            col = self._field(before + (" $" if "$" in t[s:e] else ""), after, first, pct)
            if col is None:
                continue
            scale = 1.0
            if col in ("recency_days", "tenure_days"):
                unit = re.match(r"\s*(day|week|month|year)", after)
                scale = {"day": 1, "week": 7, "month": 30, "year": 365}[unit[1]] if unit else 1
            if pct:
                scale = 0.01
            if col == "spend_change" and re.search(r"drop|fall|fell|declin|decreas|down|less", before + after[:20]):
                scale, op = -0.01, {">": "<", ">=": "<=", "<": ">", "<=": ">="}.get(op, op)
            v = tuple(x * scale for x in v) if op == "between" else v * scale
            out.append(Filter(col, op, v))
            spans.append((s, e))
        for s, e in spans:
            t = t[:s] + " " * (e - s) + t[e:]
        return out, t

    def _category(self, words):
        """Categories named directly, by a common synonym, or by a close embedding match."""
        hits = []
        for c in self.categories:
            known = set(re.findall(r"[a-z]+", c)) | set(CATEGORY_WORDS.get(c, "").split())
            if known & set(words):
                hits.append(c)
        if hits or not self.categories:
            return hits
        rest = [w for w in words if w not in STOP and len(w) > 3]
        if rest:
            sim = embed(rest) @ self.category_vectors.T
            i, j = np.unravel_index(sim.argmax(), sim.shape)
            if sim[i, j] > 0.55:
                return [self.categories[j]]
        return []

    def _normalise(self, t):
        """Typos, number words and nicknames, so the rules below only see one spelling."""
        for alias, city in CITY_ALIASES.items():
            if city in self._city_names:
                t = re.sub(rf"\b{alias}\b", city, t)
        number = "|".join(w for w in WORDS if w != "one")
        t = re.sub(rf"\b({number})\b", lambda m: str(WORDS[m[1]]), t)
        t = re.sub(r"\b(\d+) hundred\b", lambda m: str(int(m[1]) * 100), t)
        t = re.sub(r"\b(\d+) (?:thousand|grand)\b", r"\1k", t)
        t = re.sub(r"\b(\d+) million\b", r"\1m", t)
        t = re.sub(r"\b(\d+) (and|to) (\d+)k\b", r"\1k \2 \3k", t)
        t = re.sub(r"\b(?:a|the) (hundred|thousand)\b", lambda m: {"hundred": "100", "thousand": "1k"}[m[1]], t)
        t = re.sub(r"\bsix[- ]figures?(?: income| salary)?|\b6[- ]figures?(?: income| salary)?", "income at least 100k", t)
        t = re.sub(r"\b(under|over|below|above)[ -](\d0)s\b", r"\1 \2", t)
        t = re.sub(r"\b(\d0)[- ]?somethings?\b", r"\1s", t)
        t = re.sub(r"\b(?:in|for) (?:over |more than )?a (year|month|week)\b", r"in 1 \1", t)
        t = re.sub(r"\bnew customers (?:from|in|over) the (?:past|last)", "joined in the last", t)
        t = re.sub(r"\ba lot of (transactions|purchases|orders),? (?:say )?(\d+)", r"\2 \1", t)
        t = re.sub(r"\bhalved\b", "dropped by at least 50%", t)
        t = re.sub(r"\bdoubled\b", "increased by at least 100%", t)
        t = re.sub(r"\bteen(?:ager)?s?\b", "aged 13 to 19", t)
        t = re.sub(r"\b(this|past|last) week\b", "in the last 7 days", t)
        t = re.sub(r"\b(this|past|last) month\b", "in the last 30 days", t)
        names = {w for c in self.cities + self.categories for w in re.findall(r"[a-z]+", str(c).lower())}
        words = VOCAB | names
        known = words | STOP | {w for v in CATEGORY_WORDS.values() for w in v.split()} | set(WORDS)

        def fix(m):
            w = m[0]
            if len(w) < 5 or w in known or w.rstrip("s") in known or w in self.ids or NEUTRAL.match(w) or any(re.search(x, w) for x in IMPLIES.values()):
                return w
            close = difflib.get_close_matches(w, words, n=1, cutoff=0.86)
            return close[0] if close else w
        return re.sub(r"[a-z]+", fix, t)

    def parse(self, text):
        t = " " + text.lower().replace("’", "'") + " "
        t = self._normalise(t)
        q = Question()
        q.customer_ids = [self.ids[w] for w in dict.fromkeys(re.findall(r"[\w@.\-]+", t.replace("?", " ")))
                          if w in self.ids and not (w.isdigit() and not re.search(rf"customer\s+#?{w}\b", t))]
        if q.customer_ids:
            q.intent = "customer"
            return q

        top = re.search(r"\b(?:top|first|biggest|largest|best|show(?: me)?) (\d{1,3})\b(?!\s?(?:%|k\b))", t)
        if top:
            q.limit = int(top[1])
            t = t.replace(top[0], " top ")

        f = q.filters
        # places
        cities = [c for c in self.cities if re.search(rf"\b{re.escape(c.lower())}\b", t)]
        if cities:
            negated = re.search(rf"(?:not (?:in|from|living in)|outside(?: of)?|except(?: for)?|excluding) (?:{'|'.join(re.escape(c.lower()) for c in cities)})", t)
            f.append(Filter("city", "not in" if negated else "in", cities))
            for c in cities:
                t = t.replace(c.lower(), " ")
        for s in self.segments:
            if s.lower() in t:
                f.append(Filter("segment", "in", [s]))
                t = t.replace(s.lower(), " ")

        # risk
        leave = (r"(?:churn\w*|leav(?:e|ing)|quit|cancel|los(?:e|ing) them|(?:might|could|may) (?:we |i )?lose|drift\w* away|\brisky\b|stop (?:using|buying|shopping)|"
                 r"in danger|at risk|slipping away|bail\w*|defect\w*|walk(?:ing)? away|jump(?:ing)? ship)")
        b = r"(?:high|medium|moderate|low|highest|lowest)"
        band = re.search(rf"\b({b})(?:er)?(?: (?:or|and|to) ({b}))?[ -]?(?:churn |attrition )?risk", t)
        safe = re.search(rf"{NOT} (?:\w+ ){{0,3}}?(?:{leave})", t)
        if re.search(r"\b(lapsed|lost|inactive|former|gone|churned)\b|(?:have|has|had|'ve) stopped (?:buying|shopping|using)", t) and not re.search(r"\d+ (days|weeks|months)", t):
            negated = re.search(NOT + r" (?:\w+ ){0,2}?(?:lapsed|lost|inactive|gone|churned)", t)
            f.append(Filter("risk_band", "not in" if negated else "in", ["Lapsed"]))
        elif re.search(r"\b(?:active|current) (?:customers|clients|members|accounts|users)", t):
            f.append(Filter("risk_band", "not in", ["Lapsed"]))
        elif band:
            plain = {"moderate": "medium", "highest": "high", "lowest": "low"}
            bands = [plain.get(w, w).capitalize() for w in band.groups() if w]
            negated = re.search(NOT + r" (?:\w+ ){0,3}$", t[:band.start()])
            if negated:
                bands = [x for x in ("High", "Medium", "Low") if x not in bands]
            f.append(Filter("risk_band", "in", bands))
        elif safe:
            f.append(Filter("risk_band", "in", ["Low"]))
        elif re.search(leave, t) and not re.search(r"churn (?:risk|rate|probability) (?:by|per|over|above|below)", t) \
                and not re.search(r"(?:unlikely|not likely) to", t):
            f.append(Filter("risk_band", "in", ["High"]))
        elif re.search(r"(?:unlikely|not likely) to (?:churn|leave)", t):
            f.append(Filter("risk_band", "in", ["Low"]))

        numeric, t = self._numbers(t)
        q.unused = [m[0].strip() for m in re.finditer(NUM, t)]
        f += numeric
        used = {x.column for x in f}

        # words that stand for a number
        def add(col, op, v, rx):
            if col not in used and re.search(rx, t) and pd.notna(v):
                f.append(Filter(col, op, v))
                used.add(col)
                return True
        q25, q75 = self.q.loc[.25], self.q.loc[.75]
        add("age", "<", 30, r"\byoung(?:er)?\b(?! than)|gen z")
        add("age", ">=", 60, r"\b(?:seniors?|elderly|older (?:customers|people|clients)|retirees?|retired)\b")
        add("income", ">=", q75.income, r"high[- ](?:income|earn\w+)|wealth(?:y|iest)|affluent|deep pockets|well[- ]off|\brich\b|well[- ]paid")
        add("income", "<=", q25.income, r"low[- ](?:income|earn\w+)")
        add("total_spend", ">=", q75.total_spend,
            r"(?:big|high|top|biggest|heavy|highest)[- ]?(?:est)?[- ]?spend\w*|spend\w* (?:heavily|the most|a lot)(?! (?:on|at))|high[- ]value|most valuable|best customers|\bvips?\b")
        add("total_spend", "<=", q25.total_spend, r"(?:low|light)[- ]?spend\w*|low[- ]value")
        if add("credit_score", ">=", 700, r"(?:good|strong|healthy|excellent|high) credit"):
            t = t.replace("healthy credit", " ")   # not the health category
        add("credit_score", "<", 600, r"(?:poor|bad|weak|low) credit")
        add("tenure_days", ">=", q75.tenure_days,
            r"\bloyal\b|long[- ](?:standing|term|time)|with us (?:for )?(?:a|the) long|oldest customers")
        add("tenure_days", "<=", 90, r"\bnew(?:est)? (?:customers|clients|accounts)|recently joined")
        if "online_share" not in used:
            if re.search(r"never[\w ]{0,12} online", t):
                f.append(Filter("online_share", "<=", 0))
            elif re.search(r"(?:only|exclusively|always)[\w ]{0,12} online", t):
                f.append(Filter("online_share", ">=", 1))
            elif re.search(r"(?:rarely|seldom|hardly|don't|do not)[\w ]{0,12} online|in[- ]stores?\b|offline", t):
                f.append(Filter("online_share", "<", 0.25))
            elif re.search(r"\bonline\b", t):
                f.append(Filter("online_share", ">", 0.5))
        if "spend_change" not in used:
            add("spend_change", "<", -0.25, r"spend\w* (?:\w+ )?(?:dropp|fall|fell|declin|decreas|shrink)\w*|(?:declining|falling|dropping|decreasing|shrinking) spend|spending less")
            add("spend_change", ">", 0.25, r"(?:growing|rising|increasing) spend|spend\w* (?:\w+ )?(?:grow\w*|increas\w*|rising|risen|rises)|spending more")

        cats = self._category(re.findall(r"[a-z]+", t))
        if cats:
            stems = "|".join({w for c in cats for w in [*re.findall(r"[a-z]+", c), *CATEGORY_WORDS.get(c, "").split()]})
            negated = re.search(rf"{NOT} (?:\w+ ){{0,2}}?(?:{stems})\b", t)
            f.append(Filter("top_category", "not in" if negated else "in", cats))

        # what is being asked for
        measures = [("churn_prob", r"churn|risk"), ("credit_score", r"credit"), ("income", r"income|earn"),
                    ("avg_ticket", r"(?:average|avg) (?:purchase|transaction|order|ticket)|(?:purchase|order) (?:size|value)"),
                    ("age", r"\bage\b|\bold\b"), ("txn_count", r"transactions|purchases|orders"),
                    ("total_spend", r"spen[dt]\w*|revenue|value|money")]
        asked = re.sub(r"\b(?:who|that|with|whose|at|in|from) .*", " ", t)
        measure = next((c for c, rx in measures if re.search(rx, asked)), None)
        group = re.search(r"\b(?:by|per|each|across|which|what) (segment|city|cities|categor\w+|risk(?: level| band)?)s?\b", t)
        if group and not re.search(r"\bcustomers (?:are|do|have)", t):
            q.group = {"s": "segment", "c": "city", "r": "risk_band"}[group[1][0]] if not group[1].startswith("cat") else "top_category"
            q.intent, q.measure = "breakdown", measure
            f[:] = [x for x in f if x.column != q.group]
            f[:] = [x for x in f if x.column != measure]
            if measure == "churn_prob":
                f[:] = [x for x in f if x.column != "risk_band"]
        elif re.search(r"\bhow many\b|\bnumber of\b|\bcount\b|what (?:share|percentage|percent|proportion)", t):
            q.intent = "count"
        elif re.search(r"\b(?:average|avg|mean|typical)\b", t) and measure and not any(x.column == measure for x in f):
            q.intent, q.measure = "average", measure
        elif re.search(r"\btotal\b", t) and measure == "total_spend" and "total_spend" not in used:
            q.intent, q.measure = "total", measure
        if q.intent == "list":
            cols = [x.column for x in f]
            if any(x.column == "risk_band" and x.value == ["High"] for x in f):
                q.sort = ("spend_at_risk", False)
            elif "total_spend" in cols or re.search(r"\btop\b|biggest|most valuable", t):
                q.sort = ("total_spend", False)
            elif numeric:
                q.sort = (numeric[0].column, numeric[0].op in ("<", "<="))
        about = [c for c in (q.measure, q.group, q.sort and q.sort[0]) if c]
        about += ["risk_band"] if "churn_prob" in about or "spend_at_risk" in about else []
        q.unused += self._ignored(text, [*f, *(Filter(c, "in", []) for c in about)])
        return q

    def _ignored(self, text, filters):
        """Content words that no rule knows. Shown to the user, because a silent miss looks like an answer."""
        columns = {x.column for x in filters}
        used = " ".join(str(x).lower() for x in filters)
        used += " " + " ".join(CATEGORY_WORDS.get(c, "") for x in filters if x.column == "top_category" for c in x.value)
        out = []
        for w in re.findall(r"[a-z]{3,}", self._normalise(" " + text.lower().replace("’", "'") + " ").replace("new york", "")):
            implied = [c for c, rx in IMPLIES.items() if re.search(rx, w)]
            if implied:
                if not columns & set(implied) and not (columns & {"recency_days"} and implied == ["tenure_days"]):
                    out.append(w)
            elif len(w) > 3 and w not in STOP and w not in VOCAB and w not in used and not NEUTRAL.match(w):
                out.append(w)
        return list(dict.fromkeys(out))

    # ---- finding and answering ------------------------------------------------------

    def retrieve(self, text, k=10, question=None):
        """Row numbers of the customers to show, best first. This is what the evaluation measures."""
        q = question or self.parse(text)
        if q.customer_ids:
            return np.flatnonzero(self.df.customer_id.astype(str).isin(q.customer_ids))
        if not q.filters:
            if q.sort:
                return self.df[q.sort[0]].astype(float).sort_values(ascending=q.sort[1]).index.to_numpy()[:k]
            return self.index.search(embed([text])[0], k)
        rows = np.flatnonzero(self._mask(q))
        if q.sort:
            return self.df.loc[rows, q.sort[0]].astype(float).sort_values(ascending=q.sort[1]).index.to_numpy()[:k]
        return self.index.search(embed([text])[0], min(k, len(rows)), allowed=rows)

    def _mask(self, q):
        m = np.ones(len(self.df), bool)
        for x in q.filters:
            m &= x.mask(self.df).to_numpy()
        return m

    def answer(self, text, filters=None):
        """`filters` replaces the ones the rules found, for when an LLM has read the question."""
        q = self.parse(text)
        if filters is not None and q.intent != "customer":
            q.filters, q.unused = [x for x in filters if x.column != q.group], []
            if q.intent == "list" and any(x.column == "risk_band" and x.value == ["High"] for x in filters):
                q.sort = ("spend_at_risk", False)
        if q.intent == "customer":
            rows = self.retrieve(text, question=q)
            d = self.df.iloc[rows]
            return Answer("\n\n".join(self.texts[i] for i in rows), q, len(d), d, d, [])
        semantic = not q.filters and q.intent == "list" and not q.sort
        d = self.df[self._mask(q)]
        shown = self.df.iloc[self.retrieve(text, q.limit, q)]
        n, total = len(d), len(self.df)
        money = lambda v: f"${v:,.0f}"
        fmt = lambda col, v: money(v) if col in MONEY else f"{v:.1%}" if col in SHARE else f"{v:,.1f}"

        if semantic:
            return Answer("I couldn't turn that into an exact filter, so these are the customers whose profiles read "
                          "closest to your question. Treat them as a starting point, not a complete list.",
                          q, len(shown), shown, shown, [], semantic=True)
        if n == 0:
            return Answer("No customers match all of those conditions. Try removing one.", q, 0, d, d, [])
        if q.intent == "breakdown":
            g = d.groupby(q.group)
            t = pd.DataFrame({"customers": g.size()})
            col = q.measure or "customers"
            if q.measure:
                t[LABEL[col]] = g[col].mean()
                col = LABEL[col]
            t = t.sort_values(col, ascending=False).dropna().reset_index()
            t = t.rename(columns={q.group: LABEL[q.group]})
            if t.empty:
                return Answer("There is no data for that breakdown.", q, 0, t, t, [])
            lead = t.iloc[0]
            value = f"{lead[col]:,.0f} customers" if not q.measure else f"an average {LABEL[q.measure].removeprefix('average ')} of {fmt(q.measure, lead[col])}"
            return Answer(f"**{lead.iloc[0]}** comes first with {value}.", q, n, t, t, [])

        facts = [f"{n:,} of {total:,} customers match ({n / total:.1%})",
                 f"their total spend is {money(d.total_spend.sum())}, an average of {money(d.total_spend.mean())} each"]
        if d.spend_at_risk.sum() > 0:
            facts.append(f"expected loss over the next period if nothing changes is {money(d.spend_at_risk.sum())}")
        if q.intent in ("average", "total"):
            v = d[q.measure].astype(float)
            lead = (f"The average {LABEL[q.measure].removeprefix('average ')} is **{fmt(q.measure, v.mean())}** (median {fmt(q.measure, v.median())})"
                    if q.intent == "average" else f"Total spend is **{money(v.sum())}**")
            text_out = f"{lead}, across {n:,} customers."
        else:
            text_out = (f"**{n:,} customers** match, {n / total:.1%} of the {total:,} in this data. " if q.filters
                        else f"No filter applied, so this covers all **{total:,} customers**. ") + \
                       f"They have spent {money(d.total_spend.sum())} in total, {money(d.total_spend.mean())} each on average."
            if any(x.column == "risk_band" and x.value == ["High"] for x in q.filters):
                text_out += f" About {money(d.spend_at_risk.sum())} of spending over the next period is at risk."
        order = d.sort_values(q.sort[0], ascending=q.sort[1]) if q.sort else d
        return Answer(text_out, q, n, shown, order, facts)

    def context(self, answer, limit=8):
        """What an LLM is given: computed facts plus the profiles shown. Nothing else leaves the app."""
        rows = [i for i in answer.table.index[:limit] if "customer_id" in answer.table]
        return "\n".join([f"FACT: {x}" for x in answer.facts] + [f"PROFILE: {self.texts[i]}" for i in rows])
