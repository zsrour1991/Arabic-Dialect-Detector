"""
Pydantic schemas for chunk-level and full-video Arabic dialect detection
powered by Gemini 3.8 Flash (`gemini-3.8-flash`).
"""

from typing import Any, List, Optional
from pydantic import BaseModel, Field


class CandidateDialect(BaseModel):
    regional_group: str = Field(
        description="Tier 1 regional dialect group in English (e.g., 'Gulf (Khaliji)', 'Levantine (Shami)', 'Modern Standard Arabic (MSA)', 'Egyptian (Masri)', 'Maghrebi', 'Mesopotamian (Iraqi)')."
    )
    regional_group_ar: str = Field(
        description="Tier 1 regional dialect group in Arabic (e.g., 'خليجي', 'شامي', 'فصحى', 'مصري')."
    )
    country_dialect: str = Field(
        description="Tier 2 country-level dialect in English (e.g., 'Saudi', 'Bahraini', 'Lebanese', 'MSA', 'Kuwaiti', 'Emirati', 'Qatari', 'Syrian', 'Jordanian', 'Palestinian', 'Egyptian')."
    )
    country_dialect_ar: str = Field(
        description="Tier 2 country-level dialect in Arabic (e.g., 'سعودي', 'بحريني', 'لبناني', 'فصحى')."
    )
    sub_dialect: str = Field(
        description="Specific sub-dialect or register (e.g., 'Najdi (Riyadh/Central)', 'Hijazi (Jeddah/Western)', 'Sharqawi (Eastern Saudi)', 'Bahrani', 'Bahraini Sunni Khaliji', 'Beiruti / Mount Lebanon', 'Media Broadcast MSA')."
    )
    probability_percent: int = Field(
        ge=0,
        le=100,
        description="Estimated probability/likelihood percentage (0-100) that this dialect matches the spoken audio.",
    )
    confidence_level: str = Field(
        description="Confidence level: 'High', 'Medium', or 'Low'."
    )
    distinguishing_reasons: str = Field(
        description="Concise explanation of the acoustic, phonetic, morphological, and lexical evidence supporting this candidate."
    )


class PhoneticMarker(BaseModel):
    timestamp: str = Field(
        description="Timestamp in MM:SS format where this phonetic feature is heard."
    )
    feature_name: str = Field(
        description="Linguistic name of the phonetic/phonological feature (e.g., 'Realization of ق (qāf) as [g]', 'Shift of ج (jīm) to [y]', 'Imāla (إمالة) on final feminine vowel', 'Bahrani ث -> ف shift')."
    )
    arabic_word_heard: str = Field(
        description="The exact Arabic word or phrase as spoken in the audio."
    )
    phonetic_realization: str = Field(
        description="How the sound was pronounced (e.g., '[g] instead of [q] in قال -> گال', '[ʔ] glottal stop in قلت -> ئلت', '[tʃ] affrication in كيف -> چيف')."
    )
    diagnostic_value: str = Field(
        description="Why this phonetic realization points to the detected dialect vs. neighboring dialects."
    )


class LexicalMarker(BaseModel):
    timestamp: str = Field(
        description="Timestamp in MM:SS format where this word or expression occurs."
    )
    word_or_phrase_ar: str = Field(
        description="The dialectal or MSA word/phrase in Arabic script (e.g., 'شحوال', 'وشلونك', 'هلق', 'كرمال', 'ذحين')."
    )
    transliteration: str = Field(
        description="Phonetic transliteration of the word/phrase (e.g., 'sh-ḥwāl', 'wishlōnak', 'hallaʾ', 'kirmēl')."
    )
    meaning_en: str = Field(
        description="English meaning of the word or phrase in context."
    )
    associated_dialect: str = Field(
        description="Which dialect(s) this lexical item is characteristic of (e.g., 'Bahraini', 'Saudi (Najdi)', 'Lebanese', 'MSA')."
    )
    why_diagnostic: str = Field(
        description="How this word helps separate the speaker's dialect from other Arabic varieties."
    )


class ChunkSpeakerInfo(BaseModel):
    speaker_label: str = Field(
        description="Consistent gender-neutral speaker identifier based on voice acoustics and turn order (e.g., 'Speaker 1 (Host)', 'Speaker 2 (Guest)', or 'Speaker 1', 'Speaker 2'). Do NOT guess Male/Female gender."
    )
    detected_regional_group: str = Field(
        description="Tier 1 regional group spoken by this speaker in this chunk (e.g., 'Gulf (Khaliji)', 'Levantine (Shami)', 'MSA')."
    )
    detected_country_dialect: str = Field(
        description="Tier 2 country-level dialect for this speaker (e.g., 'Saudi', 'Bahraini', 'Lebanese', 'Syrian', 'Iraqi', 'MSA')."
    )
    detected_country_dialect_ar: str = Field(
        default="",
        description="Tier 2 country-level dialect in Arabic for this speaker (e.g., 'سوري', 'عراقي', 'لبناني', 'سعودي', 'بحريني', 'فصحى').",
    )
    sub_dialect: str = Field(
        description="Specific sub-dialect for this speaker (e.g., 'Najdi', 'Hijazi', 'Sharqawi', 'Bahrani', 'Beiruti', 'Damascene', 'Baghdadi')."
    )
    msa_mixing_percent: int = Field(
        ge=0,
        le=100,
        description="Estimated percentage (0-100%) of Modern Standard Arabic (Fusha) mixed into this speaker's speech in this chunk.",
    )
    speaker_reliability: str = Field(
        description="Reliability of speaker diarization & dialect attribution in this chunk: 'High', 'Medium', or 'Low'."
    )
    notes: str = Field(
        description="Brief note on this speaker's voice, turn-taking, quote, or code-switching in this chunk."
    )


class ChunkDialectAnalysis(BaseModel):
    """Structured schema returned by Gemini 3.8 Flash for each 30-60s FFmpeg audio chunk."""

    is_arabic_speech_present: bool = Field(
        description="True if intelligible spoken Arabic is heard in this audio chunk; False if silence, music-only, or non-Arabic speech."
    )
    audio_quality_note: str = Field(
        description="Brief assessment of audio clarity (e.g., 'Clear studio speech', 'Heavy background music', 'Music/singing only', 'Non-Arabic speech')."
    )
    dominant_regional_group: str = Field(
        description="Primary Tier 1 Regional Group in this chunk (e.g., 'Gulf (Khaliji)', 'Levantine (Shami)', 'Modern Standard Arabic (MSA)', 'Egyptian (Masri)', 'Maghrebi', 'Mesopotamian (Iraqi)', 'No Arabic Speech')."
    )
    dominant_regional_group_ar: str = Field(
        description="Primary Tier 1 Regional Group in Arabic (e.g., 'خليجي', 'شامي', 'اللغة العربية الفصحى', 'مصري', 'لا يوجد كلام عربي')."
    )
    dominant_country_dialect: str = Field(
        description="Primary Tier 2 Country-Level Dialect heard in this chunk (e.g., 'Saudi', 'Bahraini', 'Lebanese', 'Modern Standard Arabic (MSA)', 'Kuwaiti', 'Emirati', 'Qatari', 'Syrian', 'Jordanian', 'Palestinian', 'Egyptian', 'Iraqi', 'Moroccan', 'None')."
    )
    dominant_country_dialect_ar: str = Field(
        description="Primary Tier 2 Country-Level Dialect in Arabic (e.g., 'سعودي', 'بحريني', 'لبناني', 'فصحى', 'غير متاح')."
    )
    dominant_sub_dialect: str = Field(
        description="Specific sub-dialect or register heard in this chunk (e.g., 'Najdi (Riyadh/Central)', 'Hijazi (Jeddah/Western)', 'Sharqawi (Eastern Saudi)', 'Bahraini Sunni Khaliji', 'Bahrani', 'Beiruti / Mount Lebanon', 'Media Broadcast MSA')."
    )
    dominant_sub_dialect_ar: str = Field(
        description="Specific sub-dialect or register in Arabic (e.g., 'نجدي', 'حجازي', 'شرقاوي', 'بحريني خليجي', 'بحراني', 'بيروتي', 'فصحى إعلامية')."
    )
    confidence_percent: int = Field(
        ge=0,
        le=100,
        description="Confidence percentage (0-100) in this chunk's dialect classification.",
    )
    is_dialect_ambiguous: bool = Field(
        description="True if two close dialects (e.g., Bahraini vs. Eastern Saudi, or White Dialect) cannot be separated with high certainty in this chunk alone."
    )
    top_candidates: List[CandidateDialect] = Field(
        description="Top 2 to 3 candidate dialects for this audio chunk with probabilities summing to ~100%."
    )
    speakers_detected: List[ChunkSpeakerInfo] = Field(
        description="Speakers heard in this audio chunk with reliability ratings and code-switching percentages."
    )
    phonetic_markers: List[PhoneticMarker] = Field(
        description="Key phonetic/phonological realizations heard in this chunk (e.g., qāf, jīm, kāf, imāla, intonation)."
    )
    lexical_markers: List[LexicalMarker] = Field(
        description="Key dialectal words, greetings, slang, or MSA connectors heard in this chunk."
    )
    verbatim_arabic_transcript: str = Field(
        description="Verbatim Arabic transcription of the representative speech in this chunk (preserving dialectal spelling)."
    )
    english_translation: str = Field(
        description="English translation of the verbatim Arabic transcription."
    )
    chunk_reasoning_en: str = Field(
        description="Concise English explanation of why this chunk was classified as this dialect (and how overlapping dialects were disambiguated)."
    )
    chunk_reasoning_ar: str = Field(
        description="Concise Arabic explanation (ملخص تحليل المقطع الصوتي) of the dialect features heard in this chunk."
    )


class FastChunkDialectSchema(BaseModel):
    """
    Ultra-low-latency flat JSON schema (zero nested $defs) for fast Gemini Flash decoding.
    Cuts output tokens by ~75% while preserving all linguistic evidence fields.
    """

    is_arabic: bool = Field(default=True, description="True if intelligible spoken Arabic is heard; False if non-Arabic, music, or silence.")
    audio_note: str = Field(default="Clear speech", description="Short audio quality note (e.g. 'Clear speech', 'Music/Noise', 'Non-Arabic').")
    regional_group: str = Field(default="Unknown", description="Tier 1 group: 'Gulf (Khaliji)', 'Levantine (Shami)', 'Modern Standard Arabic (MSA)', 'Egyptian (Masri)', 'Maghrebi', 'Mesopotamian (Iraqi)', 'Sudanese', 'Yemeni', or 'No Arabic Speech'.")
    regional_group_ar: str = Field(default="غير محدد", description="Tier 1 group in Arabic: 'خليجي', 'شامي', 'فصحى', 'مصري', 'مغاربي', 'عراقي', or 'لا يوجد كلام عربي'.")
    dialect: str = Field(default="Unknown", description="Tier 2 country dialect: 'Lebanese', 'Saudi', 'Bahraini', 'Modern Standard Arabic (MSA)', 'Kuwaiti', 'Emirati', 'Qatari', 'Syrian', 'Jordanian', 'Palestinian', 'Egyptian', 'Iraqi', 'Moroccan', or 'No Arabic Speech'.")
    dialect_ar: str = Field(default="غير محدد", description="Tier 2 country dialect in Arabic: 'لبناني', 'سعودي', 'بحريني', 'فصحى', etc.")
    sub_dialect: str = Field(default="General", description="Sub-dialect: e.g. 'Beiruti / Mount Lebanon', 'Najdi', 'Hijazi', 'Sharqawi', 'Bahraini Sunni Khaliji', 'Bahrani', 'Media Broadcast MSA'.")
    sub_dialect_ar: str = Field(default="عام", description="Sub-dialect in Arabic: e.g. 'بيروتي', 'نجدي', 'حجازي', 'شرقاوي', 'بحريني خليجي', 'بحراني', 'فصحى إعلامية'.")
    confidence: int = Field(default=80, ge=0, le=100, description="Confidence 0-100.")
    runner_up_dialect: str = Field(default="None", description="Second most likely dialect name in English (or 'None').")
    runner_up_dialect_ar: str = Field(default="", description="Second most likely dialect name in Arabic.")
    runner_up_sub_dialect: str = Field(default="General", description="Sub-dialect for runner-up.")
    runner_up_prob: int = Field(default=0, ge=0, le=100, description="Probability 0-100 for runner-up.")
    speaker_label: str = Field(default="Speaker 1", description="Primary speaker label e.g. 'Speaker 1 (Host)'.")
    speakers: List[Any] = Field(
        default_factory=list,
        description=(
            "All distinct speakers heard in this segment (1 or more, e.g. Speaker 1 and Speaker 2 in an interview). "
            "Format each item as: 'Speaker Label | Regional Group | Country Dialect | Country Dialect Arabic | Sub-Dialect | Confidence% | MSA Mixing% | Verbatim Arabic Quote | Brief linguistic note'."
        ),
    )
    msa_mixing_percent: int = Field(default=0, ge=0, le=100, description="MSA mixing percentage 0-100.")
    phonetic_cues: List[str] = Field(
        default_factory=list,
        description="1 to 3 items formatted as 'MM:SS | feature | Arabic word | realization | diagnostic reason'.",
    )
    lexical_cues: List[str] = Field(
        default_factory=list,
        description="1 to 3 items formatted as 'MM:SS | Arabic word | transliteration | English meaning | diagnostic reason'.",
    )
    arabic_quote: str = Field(default="", description="Short verbatim Arabic quote (1 sentence, max 15 words).")
    english_translation: str = Field(default="", description="Short English translation of the quote.")
    reasoning_en: str = Field(default="", description="1 concise sentence explaining the dialect verdict (mentioning Speaker 1 & Speaker 2 if multi-speaker).")
    reasoning_ar: str = Field(default="", description="جملة واحدة مختصرة تشرح سبب تحديد اللهجة (مع ذكر لهجة المتحدث الأول والثاني إن وجد أكثر من متحدث).")

    def to_chunk_analysis(self, default_ts: str = "00:00") -> ChunkDialectAnalysis:
        primary_prob = max(0, min(100, self.confidence))
        runner_prob = max(0, min(100 - primary_prob, self.runner_up_prob))
        cands: List[CandidateDialect] = []
        if self.is_arabic:
            cands.append(
                CandidateDialect(
                    regional_group=self.regional_group,
                    regional_group_ar=self.regional_group_ar,
                    country_dialect=self.dialect,
                    country_dialect_ar=self.dialect_ar,
                    sub_dialect=self.sub_dialect,
                    probability_percent=primary_prob if runner_prob > 0 else 100,
                    confidence_level="High" if self.confidence >= 75 else ("Medium" if self.confidence >= 50 else "Low"),
                    distinguishing_reasons=self.reasoning_en,
                )
            )
            if self.runner_up_dialect and self.runner_up_dialect.lower() not in ("none", "n/a", "") and runner_prob > 0:
                cands.append(
                    CandidateDialect(
                        regional_group=self.regional_group,
                        regional_group_ar=self.regional_group_ar,
                        country_dialect=self.runner_up_dialect,
                        country_dialect_ar=self.runner_up_dialect_ar or self.runner_up_dialect,
                        sub_dialect=self.runner_up_sub_dialect or "General",
                        probability_percent=runner_prob,
                        confidence_level="Low" if runner_prob < 35 else "Medium",
                        distinguishing_reasons="Secondary regional candidate.",
                    )
                )

        phon_list: List[PhoneticMarker] = []
        for item in self.phonetic_cues[:4]:
            if not isinstance(item, str):
                continue
            parts = [p.strip() for p in item.split("|")]
            phon_list.append(
                PhoneticMarker(
                    timestamp=parts[0] if len(parts) > 0 and ":" in parts[0] else default_ts,
                    feature_name=parts[1] if len(parts) > 1 else item,
                    arabic_word_heard=parts[2] if len(parts) > 2 else "",
                    phonetic_realization=parts[3] if len(parts) > 3 else "",
                    diagnostic_value=parts[4] if len(parts) > 4 else self.dialect,
                )
            )

        lex_list: List[LexicalMarker] = []
        for item in self.lexical_cues[:4]:
            if not isinstance(item, str):
                continue
            parts = [p.strip() for p in item.split("|")]
            lex_list.append(
                LexicalMarker(
                    timestamp=parts[0] if len(parts) > 0 and ":" in parts[0] else default_ts,
                    word_or_phrase_ar=parts[1] if len(parts) > 1 else item,
                    transliteration=parts[2] if len(parts) > 2 else "",
                    meaning_en=parts[3] if len(parts) > 3 else "",
                    associated_dialect=self.dialect,
                    why_diagnostic=parts[4] if len(parts) > 4 else f"Characteristic of {self.dialect}",
                )
            )

        speakers: List[ChunkSpeakerInfo] = []
        if self.is_arabic:
            for sp_idx, sp_item in enumerate(self.speakers[:6]):
                if isinstance(sp_item, dict):
                    sp_label = str(sp_item.get("speaker_label") or sp_item.get("label") or f"Speaker {sp_idx + 1}")
                    sp_reg = str(sp_item.get("regional_group") or self.regional_group)
                    sp_dial = str(sp_item.get("dialect") or sp_item.get("country_dialect") or self.dialect)
                    sp_dial_ar = str(sp_item.get("dialect_ar") or sp_item.get("country_dialect_ar") or "")
                    sp_sub = str(sp_item.get("sub_dialect") or "General")
                    try:
                        sp_conf = int(str(sp_item.get("confidence", self.confidence)).replace("%", "").strip())
                    except Exception:
                        sp_conf = self.confidence
                    try:
                        sp_msa = int(str(sp_item.get("msa_mixing_percent", self.msa_mixing_percent)).replace("%", "").strip())
                    except Exception:
                        sp_msa = self.msa_mixing_percent
                    sp_quote = str(sp_item.get("arabic_quote") or sp_item.get("quote") or "").strip()
                    sp_note = str(sp_item.get("notes") or sp_item.get("note") or "").strip()
                    full_note = f"«{sp_quote}» — {sp_note}" if sp_quote and sp_note else (f"«{sp_quote}»" if sp_quote else sp_note or f"Spoken in {sp_dial} ({sp_sub}).")
                    speakers.append(
                        ChunkSpeakerInfo(
                            speaker_label=sp_label,
                            detected_regional_group=sp_reg,
                            detected_country_dialect=sp_dial,
                            detected_country_dialect_ar=sp_dial_ar,
                            sub_dialect=sp_sub,
                            msa_mixing_percent=max(0, min(100, sp_msa)),
                            speaker_reliability="High" if sp_conf >= 70 else "Medium",
                            notes=full_note,
                        )
                    )
                elif isinstance(sp_item, str) and sp_item.strip():
                    parts = [p.strip() for p in sp_item.split("|")]
                    sp_label = parts[0] if len(parts) > 0 and parts[0] else f"Speaker {sp_idx + 1}"
                    sp_reg = parts[1] if len(parts) > 1 and parts[1] else self.regional_group
                    sp_dial = parts[2] if len(parts) > 2 and parts[2] else self.dialect
                    sp_dial_ar = parts[3] if len(parts) > 3 else ""
                    sp_sub = parts[4] if len(parts) > 4 and parts[4] else "General"
                    try:
                        sp_conf = int(parts[5].replace("%", "").strip()) if len(parts) > 5 and parts[5] else self.confidence
                    except Exception:
                        sp_conf = self.confidence
                    try:
                        sp_msa = int(parts[6].replace("%", "").strip()) if len(parts) > 6 and parts[6] else self.msa_mixing_percent
                    except Exception:
                        sp_msa = self.msa_mixing_percent
                    sp_quote = parts[7] if len(parts) > 7 else ""
                    sp_note = parts[8] if len(parts) > 8 else ""
                    full_note = f"«{sp_quote}» — {sp_note}" if sp_quote and sp_note else (f"«{sp_quote}»" if sp_quote else sp_note or f"Spoken in {sp_dial} ({sp_sub}).")
                    speakers.append(
                        ChunkSpeakerInfo(
                            speaker_label=sp_label,
                            detected_regional_group=sp_reg,
                            detected_country_dialect=sp_dial,
                            detected_country_dialect_ar=sp_dial_ar,
                            sub_dialect=sp_sub,
                            msa_mixing_percent=max(0, min(100, sp_msa)),
                            speaker_reliability="High" if sp_conf >= 70 else "Medium",
                            notes=full_note,
                        )
                    )

            if not speakers:
                speakers.append(
                    ChunkSpeakerInfo(
                        speaker_label=self.speaker_label or "Speaker 1",
                        detected_regional_group=self.regional_group,
                        detected_country_dialect=self.dialect,
                        detected_country_dialect_ar=self.dialect_ar,
                        sub_dialect=self.sub_dialect,
                        msa_mixing_percent=max(0, min(100, self.msa_mixing_percent)),
                        speaker_reliability="High" if self.confidence >= 70 else "Medium",
                        notes=self.reasoning_en,
                    )
                )

            # Ensure every distinct speaker's dialect is also represented in top_candidates
            existing_dialects = {c.country_dialect.strip().lower() for c in cands}
            for sp in speakers:
                if sp.detected_country_dialect.strip().lower() not in existing_dialects:
                    cands.append(
                        CandidateDialect(
                            regional_group=sp.detected_regional_group,
                            regional_group_ar=sp.detected_regional_group,
                            country_dialect=sp.detected_country_dialect,
                            country_dialect_ar=sp.detected_country_dialect_ar or sp.detected_country_dialect,
                            sub_dialect=sp.sub_dialect,
                            probability_percent=max(20, min(50, 100 // max(2, len(speakers)))),
                            confidence_level=sp.speaker_reliability,
                            distinguishing_reasons=f"{sp.speaker_label}: {sp.notes}",
                        )
                    )
                    existing_dialects.add(sp.detected_country_dialect.strip().lower())

        return ChunkDialectAnalysis(
            is_arabic_speech_present=self.is_arabic,
            audio_quality_note=self.audio_note,
            dominant_regional_group=self.regional_group if self.is_arabic else "No Arabic Speech",
            dominant_regional_group_ar=self.regional_group_ar if self.is_arabic else "لا يوجد كلام عربي",
            dominant_country_dialect=self.dialect if self.is_arabic else "No Arabic Speech",
            dominant_country_dialect_ar=self.dialect_ar if self.is_arabic else "لا يوجد كلام عربي",
            dominant_sub_dialect=self.sub_dialect if self.is_arabic else self.audio_note,
            dominant_sub_dialect_ar=self.sub_dialect_ar if self.is_arabic else "غير متاح",
            confidence_percent=self.confidence if self.is_arabic else 0,
            is_dialect_ambiguous=(self.confidence < 65) if self.is_arabic else False,
            top_candidates=cands,
            speakers_detected=speakers,
            phonetic_markers=phon_list,
            lexical_markers=lex_list,
            verbatim_arabic_transcript=self.arabic_quote if self.is_arabic else "",
            english_translation=self.english_translation if self.is_arabic else "",
            chunk_reasoning_en=self.reasoning_en,
            chunk_reasoning_ar=self.reasoning_ar,
        )


class TranscriptExcerpt(BaseModel):
    timestamp_start: str = Field(description="Start timestamp in MM:SS format.")
    timestamp_end: str = Field(description="End timestamp in MM:SS format.")
    speaker_label: str = Field(description="Speaker identifier.")
    arabic_transcription: str = Field(description="Verbatim Arabic transcription preserving dialectal spelling.")
    english_translation: str = Field(description="Accurate English translation of the excerpt.")
    detected_dialect: str = Field(description="Dialect spoken in this specific excerpt.")
    linguistic_notes: str = Field(description="Brief note on key dialectal or code-switching features.")


class SpeakerSegment(BaseModel):
    speaker_label: str = Field(description="Identifier/description of the speaker based on voice.")
    time_ranges: List[str] = Field(description="List of MM:SS-MM:SS intervals where this speaker is heard.")
    dominant_regional_group: str = Field(description="Tier 1 regional group for this speaker.")
    dominant_country_dialect: str = Field(description="Tier 2 country-level dialect for this speaker.")
    dominant_country_dialect_ar: str = Field(default="", description="Tier 2 country-level dialect in Arabic for this speaker.")
    sub_dialect: str = Field(description="Sub-dialect for this speaker.")
    msa_code_switching_percent: int = Field(ge=0, le=100, description="Estimated percentage of MSA mixed in.")
    code_switching_pattern: str = Field(description="Description of how this speaker shifts between dialect and MSA.")
    reliability: Optional[str] = Field(default="High", description="Reliability of speaker attribution ('High', 'Medium', 'Low').")


class AudioQualityAndEdgeCases(BaseModel):
    is_arabic_speech_present: bool = Field(description="True if intelligible spoken Arabic is present.")
    spoken_language_detected: str = Field(description="Primary language heard.")
    has_heavy_music_or_noise: bool = Field(description="True if background music or noise impacts clarity.")
    is_dialect_ambiguous: bool = Field(description="True if two or more dialects remain closely matched.")
    ambiguity_and_overlap_analysis: str = Field(description="Detailed explanation of overlapping features or audio limitations.")


class DialectAnalysisReport(BaseModel):
    dominant_regional_group: str = Field(description="Primary Tier 1 Regional Group in English.")
    dominant_regional_group_ar: str = Field(description="Primary Tier 1 Regional Group in Arabic.")
    dominant_country_dialect: str = Field(description="Primary Tier 2 Country-Level Dialect in English.")
    dominant_country_dialect_ar: str = Field(description="Primary Tier 2 Country-Level Dialect in Arabic.")
    dominant_sub_dialect: str = Field(description="Specific sub-dialect or register in English.")
    dominant_sub_dialect_ar: str = Field(description="Specific sub-dialect or register in Arabic.")
    overall_confidence_percent: int = Field(ge=0, le=100, description="Overall confidence percentage (0-100).")
    executive_summary_en: str = Field(description="Comprehensive English summary explaining the dialect verdict.")
    executive_summary_ar: str = Field(description="Comprehensive Arabic summary explaining the dialect verdict.")
    top_candidates: List[CandidateDialect] = Field(description="Ranked list of top candidate dialects.")
    speakers_and_code_switching: List[SpeakerSegment] = Field(description="Per-speaker breakdown and MSA code-switching.")
    phonetic_markers: List[PhoneticMarker] = Field(description="Specific phonetic & phonological markers with timestamps.")
    lexical_markers: List[LexicalMarker] = Field(description="Specific dialectal words or slang with timestamps.")
    sample_transcriptions: List[TranscriptExcerpt] = Field(description="Representative verbatim Arabic quotes with translations.")
    edge_cases: AudioQualityAndEdgeCases = Field(description="Ambiguity, overlap analysis, and audio quality flags.")
