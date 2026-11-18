"""
Two-tier Arabic Dialect Taxonomy (Regional Groups -> Country-Level & Sub-Dialects)
with detailed acoustic, phonological, morphological, and lexical reference markers.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class DialectProfile:
    code: str
    regional_group: str
    regional_group_ar: str
    country_dialect: str
    country_dialect_ar: str
    sub_dialects: List[str]
    sub_dialects_ar: List[str]
    phonological_markers: List[str]
    morphological_markers: List[str]
    lexical_markers: List[str]
    prosodic_notes: str
    disambiguation_tips: str


REGIONAL_GROUPS: List[Dict[str, str]] = [
    {
        "id": "gulf",
        "name_en": "Gulf (Khaliji)",
        "name_ar": "خليجي (الخليج العربي)",
        "countries": "Saudi Arabia, Bahrain, Kuwait, UAE, Qatar, Oman",
    },
    {
        "id": "levantine",
        "name_en": "Levantine (Shami)",
        "name_ar": "شامي (بلاد الشام)",
        "countries": "Lebanon, Syria, Jordan, Palestine",
    },
    {
        "id": "msa",
        "name_en": "Modern Standard Arabic (MSA / Fusha)",
        "name_ar": "اللغة العربية الفصحى",
        "countries": "Pan-Arab (News, Formal, Academic, Religious, Literary)",
    },
    {
        "id": "egyptian",
        "name_en": "Egyptian (Masri)",
        "name_ar": "مصري",
        "countries": "Egypt (Cairene, Alexandrian, Sa'idi)",
    },
    {
        "id": "maghrebi",
        "name_en": "Maghrebi (North African / Darija)",
        "name_ar": "مغاربي (دارجة)",
        "countries": "Morocco, Algeria, Tunisia, Libya, Mauritania",
    },
    {
        "id": "mesopotamian",
        "name_en": "Mesopotamian (Iraqi)",
        "name_ar": "عراقي (رافديني)",
        "countries": "Iraq (Baghdadi, Basrawi, Moslawi)",
    },
    {
        "id": "sudanese",
        "name_en": "Sudanese",
        "name_ar": "سوداني",
        "countries": "Sudan",
    },
    {
        "id": "yemeni",
        "name_en": "Yemeni",
        "name_ar": "يمني",
        "countries": "Yemen (Sana'ani, Ta'izzi-Adeni, Hadhrami)",
    },
    {
        "id": "white_mixed",
        "name_en": "White Dialect / Pan-Arab Mixed",
        "name_ar": "عامية بيضاء / لهجة مختلطة",
        "countries": "Cross-regional media or multi-dialect code-switching",
    },
]


DIALECT_PROFILES: Dict[str, DialectProfile] = {
    "saudi": DialectProfile(
        code="saudi",
        regional_group="Gulf (Khaliji)",
        regional_group_ar="خليجي",
        country_dialect="Saudi",
        country_dialect_ar="سعودي",
        sub_dialects=[
            "Najdi (Central / Riyadh / Qassim)",
            "Hijazi (Western / Jeddah / Mecca / Medina)",
            "Sharqawi (Eastern Province / Dammam / Qatif / Ahsa)",
            "Janoubi (Southern / Asir / Jazan / Najran)",
            "Shamali (Northern / Hail / Tabuk)",
        ],
        sub_dialects_ar=[
            "نجدي (الوسطى / الرياض / القصيم)",
            "حجازي (الغربية / جدة / مكة / المدينة)",
            "شرقاوي / حساوي / قطيفي (المنطقة الشرقية)",
            "جنوبي (عسير / جازان / نجران)",
            "شمالي (حائل / تبوك)",
        ],
        phonological_markers=[
            "القاف (qāf) realized as voiced velar stop [g] across most Saudi sub-dialects.",
            "Najdi: affrication of ق (qāf) to [dz] and ك (kāf) to [ts] (كسكسة / تلتلة) near front vowels (e.g., رفيق -> رفيتس، كبد -> تسبد).",
            "Hijazi urban: interdentals ث/ذ/ظ often merge with stops/fricatives [t/s], [d/z], [dˤ/zˤ]; retention of clear [dʒ] or [ʒ] for ج.",
            "Sharqawi (Eastern): shares coastal Khaliji features where ج (jīm) shifts to [y] (e.g., دجاج -> دياي) and ك (kāf) affricates to [tʃ] (چ).",
            "Janoubi: distinct preservation of emphatic lateral or unique intonation; some sub-varieties use definite article 'am-' (أم) instead of 'al-' (ال).",
        ],
        morphological_markers=[
            "Najdi/General Saudi future prefix: بـ (b-) or راح (rāḥ).",
            "Hijazi continuous marker: قاعد (gā'id) + imperfective verb.",
            "2nd person feminine singular object/possessive suffix: ـك (-ik) in Hijazi, ـتس (-ts) in Najdi, ـچ (-tʃ) in Sharqawi.",
            "Interrogative 'what': وش (wish) in Najdi, إيش (ēsh) in Hijazi, شنو/وشهو (shinhu/wish-hu) in Eastern.",
        ],
        lexical_markers=[
            "وشلونك / شلونك (how are you)",
            "الحين / ذحين (now — الحين Najdi/Gulf, ذحين/دحين Hijazi)",
            "أبشر / سم طال عمرك (gladly / at your service)",
            "واجد / مرة (very/a lot — مرة is strongly Hijazi/Najdi, واجد is Najdi/Eastern)",
            "يا رجال / يا ولد (man / buddy)",
            "كشته (picnic/desert outing)",
            "سوالف (chats/stories)",
            "يبغى / يبي (wants — يبي Najdi, يبغى Hijazi/Southern)",
        ],
        prosodic_notes=(
            "Najdi has a measured, resonant cadence with strong stress on heavy syllables; "
            "Hijazi has a melodic, elongated vowel cadence on phrase-final syllables."
        ),
        disambiguation_tips=(
            "Distinguish Najdi/Hijazi Saudi from Bahraini by checking: "
            "(1) Najdi uses [ts]/[dz] and 'وش' / 'يبي' / 'مرة' without coastal ج->ي [y] shift; "
            "(2) Hijazi uses 'دحين' / 'إيش' / 'أبغى' / 'يا واد' and replaces interdentals with stops; "
            "(3) Eastern Saudi (Sharqawi/Ahsa/Qatif) overlaps heavily with Bahraini — look for specific Bahraini prosody and lexical markers like 'شحوال' / 'عفر' vs. Saudi 'وشلونك'."
        ),
    ),
    "bahraini": DialectProfile(
        code="bahraini",
        regional_group="Gulf (Khaliji)",
        regional_group_ar="خليجي",
        country_dialect="Bahraini",
        country_dialect_ar="بحريني",
        sub_dialects=[
            "Bahraini Sunni Khaliji (Muharraq / Riffa)",
            "Bahrani (Old Sedentary / Manama / Villages)",
        ],
        sub_dialects_ar=[
            "بحريني خليجي (المحرق / الرفاع)",
            "بحراني (المنامة / القرى)",
        ],
        phonological_markers=[
            "Sunni Khaliji Bahraini: ق (qāf) -> [g] (and occasionally [dʒ] in classic words like جليب for قليب); ج (jīm) -> [y] (e.g., ريال for رجال, ياي for جاي, مسيد for مسجد); ك (kāf) -> [tʃ] (چ) in feminine suffix and common stems (چيف، سمج).",
            "Bahrani sub-dialect: ف (fā') often replaces ث (thā') (e.g., فلافة for ثلاثة, فوم for ثوم); د (dāl) replaces ذ (dhāl); ق (qāf) is realized as [g] or [k]; distinct retention of [dʒ] for ج in many Bahrani varieties.",
            "Distinctive Bahraini vowel rounding and phrase-final pitch rise-fall contour (المدّة البحرينية).",
        ],
        morphological_markers=[
            "2nd person feminine singular suffix: ـش (-sh) in Bahrani (e.g., كيفش / شحوالش) vs. ـچ (-tʃ) in Sunni Khaliji (شلونچ).",
            "Present progressive marker: قاعد (gā'id).",
            "Question particles: شحوال (how are things), ويش / شنو (what), ليش / حق ويش (why), متى / أي حزة (when).",
        ],
        lexical_markers=[
            "شحوال / شحوالك / شخبارك (how are you — 'شحوال' is iconic Bahraini)",
            "عفر (perhaps / it seems — classic Bahrani marker)",
            "هالحزة / الحزة (at this time / right now)",
            "يبيله (it needs / let's do it)",
            "صج (really / true)",
            "وايد / واجد (a lot — وايد in Khaliji Bahraini, واجد in Bahrani)",
            "حق ويش / على ويش (why / for what)",
            "بربك / صج والله (seriously?)",
            "ما عليه (no worries / it's okay)",
        ],
        prosodic_notes=(
            "Highly distinctive sing-song pitch contour (melodic rise on the penultimate syllable "
            "followed by an elongated falling final syllable) that distinguishes Bahraini even from neighboring Qatar and Eastern Saudi."
        ),
        disambiguation_tips=(
            "To distinguish Bahraini from Saudi: "
            "Look for 'شحوال', 'عفر', 'حق ويش', 'هالحزة', the Bahrani ث->ف shift (فلافة = ثلاثة) or feminine suffix -sh (ـش), "
            "or the Khaliji Bahraini ج->ي shift ('ريال', 'ياي', 'وايد') paired with the unmistakable Bahraini melodic intonation contour."
        ),
    ),
    "lebanese": DialectProfile(
        code="lebanese",
        regional_group="Levantine (Shami)",
        regional_group_ar="شامي",
        country_dialect="Lebanese",
        country_dialect_ar="لبناني",
        sub_dialects=[
            "Beiruti / Mount Lebanon (Central Urban)",
            "Northern Lebanese (Tripoli / Zgharta / Akkar)",
            "Southern Lebanese (Jnoubi)",
            "Bekaa Valley (Beqaa'i)",
        ],
        sub_dialects_ar=[
            "بيروتي / جبل لبنان",
            "شمالي (طرابلس / زغرتا / عكار)",
            "جنوبي",
            "بقاعي",
        ],
        phonological_markers=[
            "القاف (qāf) realized as glottal stop [ʔ] (همزة) in urban/mountain Lebanese (e.g., ئلتلك for قلتلك), though retained as [q] in some Druze/rural varieties.",
            "Strong Imāla (إمالة): fronting and raising of long /ā/ toward [eː] or [iː], especially in feminine endings (ـة -> -eh/-i, e.g., مدرسة -> madraseh, حلوة -> ḥelweh) and medial ā (ناس -> nēs, باب -> bēb).",
            "الجيم (jīm) realized as voiced postalveolar fricative [ʒ] (soft French 'j').",
            "Loss of interdentals: ث -> [t] or [s] (تلاتة / ثورة -> sawra), ذ -> [d] or [z] (هيدا / استاذ -> estēz), ظ -> [dˤ] or [zˤ].",
        ],
        morphological_markers=[
            "Present indicative prefix: بـ (b-) + verb (بحكي، بتروح), and progressive particle عم (ʿam) + b-verb (عم بحكي، عم بقول).",
            "Demonstratives: هيدا / هيدي / هول (hayda / haydi / hōl — uniquely Lebanese vs. Syrian هاد/هدول).",
            "Negation: ما (mā) and sometimes post-verbal ـش (-sh) in Southern/Mountain speech (ما بعرفش / ما فيش).",
            "Possessive particle: تبع (tabaʿ).",
        ],
        lexical_markers=[
            "هلق (hallaʾ = now)",
            "شو (shū = what), كيفك (kīfak/kīfik = how are you)",
            "كرمال (kirmēl = for the sake of / because of)",
            "بدي / بدك (baddi / baddak = I want / you want)",
            "كتير (ktīr = very / a lot)",
            "هيدا / هيدي (this m./f. — strong Lebanese separator from Syrian/Jordanian)",
            "مبلا (mbalā = yes indeed, in reply to negative question)",
            "أكيد / مظبوط (definitely / right)",
            "تعا / تعي (come here)",
            "Frequent French/English lexical borrowings or code-switching (merci, bonjour, déjà, عأساس).",
        ],
        prosodic_notes=(
            "Fast-paced,fronted vowel quality with prominent phrase-final Imāla and soft [ʒ] fricatives."
        ),
        disambiguation_tips=(
            "Distinguish Lebanese from Syrian/Palestinian/Jordanian by: "
            "(1) Demonstratives 'هيدا / هيدي / هول' (Syrian uses 'هاد / هادا / هدول', Jordanian/Palestinian uses 'هاظ / هاد / هذول'); "
            "(2) Strong medial and final Imāla (/ā/ -> [ē]); "
            "(3) 'كرمال' and 'مبلا' with Beiruti cadence vs. Damascene elongated final vowels."
        ),
    ),
    "msa": DialectProfile(
        code="msa",
        regional_group="Modern Standard Arabic (MSA / Fusha)",
        regional_group_ar="اللغة العربية الفصحى",
        country_dialect="Modern Standard Arabic (MSA)",
        country_dialect_ar="العربية الفصحى الحديثة",
        sub_dialects=[
            "Media / News Broadcast MSA (فصحى الإعلام والأخبار)",
            "Academic / Formal Lecture MSA (فصحى أكاديمية ورسمية)",
            "Classical / Religious / Literary Arabic (فصحى تراثية / دينية / أدبية)",
            "Educated Spoken Arabic (فصحى مخففة / لغة المثقفين)",
        ],
        sub_dialects_ar=[
            "فصحى الإعلام والأخبار",
            "فصحى أكاديمية ورسمية",
            "فصحى تراثية / دينية / أدبية",
            "فصحى مخففة (لغة المثقفين)",
        ],
        phonological_markers=[
            "Full preservation of uvular stop ق [q] (not [g] or [ʔ]).",
            "Full preservation of interdental fricatives ث [θ], ذ [ð], ظ [ðˤ] and emphatic ض [dˤ].",
            "Standard realization of ج as [dʒ] (or [ʒ] in Levant-accented MSA).",
            "Presence of short vowel case endings (إعراب — ḍamma, fatḥa, kasra, tanwīn) especially in formal/news delivery.",
        ],
        morphological_markers=[
            "Future markers: سـ (sa-) and سوف (sawfa).",
            "Negation particles matching tense: لا (lā), لم (lam + jussive), لن (lan + subjunctive), ليس (laysa), ما (mā).",
            "Relative pronouns: الذي، التي، الذين (alladhī, allatī, alladhīna) instead of dialectal اللي (illī).",
            "Dual verb and noun inflections (ـان / ـين) preserved.",
        ],
        lexical_markers=[
            "الآن (now), ماذا / لماذا / كيف (what / why / how)",
            "هذا / هذه / هؤلاء (this / these)",
            "إذ أن / حيث أن / علاوة على ذلك / بالتالي (formal discourse connectors)",
            "يريد / نريد (wants — instead of يبي/يبغى/بدو/عايز)",
            "كثيراً / جداً (very / a lot)",
        ],
        prosodic_notes=(
            "Measured, deliberate articulation with clear consonant clusters, glottal stops (همزة القطع), and syntactic pause rules."
        ),
        disambiguation_tips=(
            "Be careful to distinguish pure MSA from 'Educated Spoken Arabic' (where a speaker uses MSA vocabulary "
            "but drops case endings and inserts dialectal connectors like 'اللي', 'يعني', 'عشان', or 'بـ' verb prefixes). "
            "Report the exact MSA vs. dialect mixing percentage when code-switching occurs."
        ),
    ),
    "other_arab": DialectProfile(
        code="other_arab",
        regional_group="Other Regional Groups (Egyptian / Maghrebi / Iraqi / Sudanese / Yemeni)",
        regional_group_ar="أقاليم عربية أخرى (مصري / مغاربي / عراقي / سوداني / يمني)",
        country_dialect="Kuwaiti / Emirati / Qatari / Omani / Syrian / Jordanian / Palestinian / Egyptian / Iraqi / Moroccan / Algerian / Tunisian / Sudanese / Yemeni",
        country_dialect_ar="كويتي / إماراتي / قطري / عماني / سوري / أردني / فلسطيني / مصري / عراقي / مغربي / جزائري / تونسي / سوداني / يمني",
        sub_dialects=[
            "Kuwaiti / Emirati / Qatari / Omani (Other Gulf)",
            "Syrian / Jordanian / Palestinian (Other Levantine)",
            "Egyptian (Cairene / Sa'idi)",
            "Iraqi (Baghdadi / Basrawi)",
            "Maghrebi (Moroccan / Algerian / Tunisian / Libyan)",
            "Sudanese / Yemeni",
        ],
        sub_dialects_ar=[
            "كويتي / إماراتي / قطري / عماني",
            "سوري / أردني / فلسطيني",
            "مصري (قاهري / صعيدي)",
            "عراقي (بغدادي / بصراوي)",
            "مغاربي (مغربي / جزائري / تونسي / ليبي)",
            "سوداني / يمني",
        ],
        phonological_markers=[
            "Egyptian: ج realized as hard velar stop [g] (جيم قاهرية), ق as [ʔ], post-positioned interrogatives (إزيك، عامل إيه، فين).",
            "Iraqi: ق->[g], ك->[tʃ], preservation of emphatic [ɫ], future راح, progressive جاي/دا (دا أحچي), lexical 'شكو ماكو', 'هسة', 'أريد'.",
            "Kuwaiti/Emirati/Qatari: Gulf ج->[y], ك->[tʃ]; Emirati 'رمسة' (speech), 'الحين', 'وايد'; Kuwaiti 'شدعوة', 'جذي', 'الحين'.",
            "Syrian/Jordanian/Palestinian: Syrian [ʔ] + 'هاد/شلونك/هلق'; Jordanian/Bedouin Palestinian [g] for ق + 'هاظ/إيش/بدي/هسا'; Urban Palestinian [ʔ] or [k] (rural) + 'إشي/هلقيت/هاد'.",
            "Maghrebi: strong short-vowel reduction (consonant clusters), negation ما...ش, verb prefix كـ/تـ (كنهدر), lexical 'بزاف' (Moroccan/Algerian) or 'برشا' (Tunisian).",
        ],
        morphological_markers=[
            "Always classify first by the Regional Group (Gulf, Levantine, Egyptian, Maghrebi, Mesopotamian, Sudanese, Yemeni, MSA), then identify the exact Country Dialect and Sub-Dialect.",
        ],
        lexical_markers=[],
        prosodic_notes="Vary by region.",
        disambiguation_tips=(
            "Always provide the two-tier classification: Regional Group first, then Country-Level Dialect and Sub-Dialect."
        ),
    ),
}


def build_taxonomy_prompt_guide() -> str:
    """Builds a structured linguistic reference guide injected into the Gemini system instruction."""
    lines = [
        "### TWO-TIER ARABIC DIALECT TAXONOMY & LINGUISTIC REFERENCE",
        "You MUST classify spoken Arabic hierarchically:",
        "1. **Tier 1 — Regional Group**: Gulf (Khaliji / خليجي), Levantine (Shami / شامي), Modern Standard Arabic (MSA / فصحى), Egyptian (Masri / مصري), Maghrebi (مغاربي), Mesopotamian (Iraqi / عراقي), Sudanese (سوداني), Yemeni (يمني), or White Dialect / Mixed (عامية بيضاء / مختلط).",
        "2. **Tier 2 — Country-Level Dialect & Sub-Dialect**: e.g., Saudi (Najdi, Hijazi, Sharqawi, Janoubi), Bahraini (Sunni Khaliji, Bahrani), Lebanese (Beiruti/Mount Lebanon, Northern, Southern, Bekaa), MSA (News/Media, Academic, Classical, Educated Spoken Arabic), Kuwaiti, Emirati, Qatari, Omani, Syrian, Jordanian, Palestinian, Egyptian, Iraqi, Moroccan, etc.",
        "",
        "#### DETAILED DIAGNOSTIC PROFILES FOR CORE & NEIGHBORING DIALECTS:",
    ]
    for profile in DIALECT_PROFILES.values():
        lines.append(
            f"\n##### {profile.country_dialect} ({profile.country_dialect_ar}) — Regional Group: {profile.regional_group} ({profile.regional_group_ar})"
        )
        lines.append(f"- **Sub-dialects**: {', '.join(profile.sub_dialects)}")
        lines.append("- **Phonological Markers**:")
        for pm in profile.phonological_markers:
            lines.append(f"  * {pm}")
        lines.append("- **Morphological Markers**:")
        for mm in profile.morphological_markers:
            lines.append(f"  * {mm}")
        if profile.lexical_markers:
            lines.append(f"- **Signature Lexical Markers**: {', '.join(profile.lexical_markers)}")
        lines.append(f"- **Prosody & Intonation**: {profile.prosodic_notes}")
        lines.append(f"- **Disambiguation Rules**: {profile.disambiguation_tips}")
    return "\n".join(lines)
