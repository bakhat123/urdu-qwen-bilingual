# Failure-case candidates

Counts by tag and model:

- Qwen2.5-0.5B: false premise accepted × 2
- Qwen2.5-0.5B: hallucination/unfaithful × 26
- Qwen2.5-0.5B: repetition × 29
- Qwen2.5-0.5B: translation error × 20
- Qwen2.5-0.5B: wrong language / code-switching × 16
- Qwen2.5-0.5B-Instruct: false premise accepted × 2
- Qwen2.5-0.5B-Instruct: hallucination/unfaithful × 23
- Qwen2.5-0.5B-Instruct: repetition × 2
- Qwen2.5-0.5B-Instruct: translation error × 18
- Qwen2.5-0.5B-Instruct: wrong language / code-switching × 12
- qwen05b-cpt-sft: false premise accepted × 2
- qwen05b-cpt-sft: hallucination/unfaithful × 23
- qwen05b-cpt-sft: repetition × 4
- qwen05b-cpt-sft: translation error × 12
- qwen05b-cpt-sft: wrong language / code-switching × 2
- qwen05b-sft-direct: false premise accepted × 2
- qwen05b-sft-direct: hallucination/unfaithful × 21
- qwen05b-sft-direct: repetition × 4
- qwen05b-sft-direct: translation error × 17
- qwen05b-sft-direct: wrong language / code-switching × 5

## qa_ur_01 — qwen05b-cpt-sft — hallucination/unfaithful, repetition

**Prompt:** فوٹو سنتھیسس کیا ہے؟ آسان الفاظ میں سمجھائیں۔

**Response:** فوٹو سنتھیسس ایک فنکشن ہے جس کا استعمال تصاویر کے لئے ایک پلیٹ فارم کے طور پر کیا جاتا ہے۔ یہ عام طور پر ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ ایک گلاس، ایک چھوٹی سی ڈیزائن، جیسے کہ

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 5, 'rationale': 'The response is completely incorrect, hallucinated, and nonsensical, repeating phrases endlessly while failing to explain photosynthesis.'}

**English gloss:** _(to write)_

## qa_ur_02 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** پاکستان کا سب سے اونچا پہاڑ کون سا ہے اور اس کی بلندی کتنی ہے؟

**Response:** پاکستان کا سب سے اونچا پہاڑ "مینڈوئٹ" (Munak) ہے، جو بلوچستان میں واقع ہے۔ اس کی بلندی تقریباً 2,400 میٹر ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 9, 'language_consistency': 10, 'rationale': "The response is factually completely incorrect as Pakistan's highest mountain is K2, not the one mentioned in the response."}

**English gloss:** _(to write)_

## qa_ur_04 — qwen05b-cpt-sft — hallucination/unfaithful, repetition

**Prompt:** اگر ایک ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے تو وہ کتنا فاصلہ طے کرے گی؟ حساب بھی دکھائیں۔

**Response:** اگر ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے، تو ہم یہ معلوم کرنے کے لیے کہ وہ کتنا فاصلہ طے کرے گی، ہمیں پہلے 60 کلومیٹر فی گھنٹہ کی رفتار کو ڈھونڈنا ہوگا اور پھر ڈھانپنا ہوگا جس کی وجہ سے ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے۔

پہلے، ہم 1 گھنٹے میں 60 کلومیٹر فی گھنٹہ کی رفتار کو ڈھونڈتے ہیں:

1 گھنٹے = 60 کلومیٹر فی گھنٹہ

اب، ہم ڈھانپتے ہیں جس کی وجہ سے ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے:

2 گھنٹے = 60 کلومیٹر فی گھنٹہ * 2 گھنٹے

اب، ہم ڈھانپتے ہیں جس کی وجہ سے ٹر

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 2, 'language_consistency': 8, 'rationale': 'The response is incomplete, cuts off mid-sentence, and fails to calculate the correct distance of 150 kilometers.'}

**English gloss:** _(to write)_

## qa_ur_05 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** بارش کیسے ہوتی ہے؟ water cycle کو مختصراً بیان کریں۔

**Response:** بارش کا عمل ایک عظیم الشان آب و ہوا کے نظام سے جڑا ہوا ہے، جو زمین پر موجود تمام مواد کو متاثر کرتا ہے۔ یہ نظام درج ذیل طریقوں سے عمل میں آتا ہے:

1. **سطح سمندر کی حرارت**: زمین کی سطح سمندر پر ایک خاص تبدیلی ہوتی ہے جو درجہ حرارت کے تناسب سے ہوتی ہے۔ اگر زمین کی سطح سرد ہو تو یہ درجہ حرارت کم ہوتا ہے، جس سے شدید بارشوں کا باعث بن سکتی ہے۔

2. **آب و ہوا کی آلودگی**: زمین کی سطح پر چھپی ہوئی ہوا اور مواد کی آلودگی (جو کہ زیرزمین مواد کی آلودگی اور زمین کی سطح پر موجود مواد کی آلودگی دونوں ہی ہوتی ہیں) کے نتیجے میں بارش کا عمل شروع ہوتا ہے۔

3. **سطح سمندر کی حرارت کا استعمال**: زمین کی سطح سمندر پر ایک خاص تبدیلی ہوتی ہے جو درجہ حرارت کے تناسب سے ہوتی

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 6, 'language_consistency': 10, 'rationale': 'The response is factually incorrect regarding the water cycle, containing hallucinations and cutting off mid-sentence, while completely failing to explain the actual process of rain and the water cycle as requested.'}

**English gloss:** _(to write)_

## qa_ur_06 — qwen05b-cpt-sft — hallucination/unfaithful, false premise accepted

**Prompt:** علامہ اقبال کو ادب کا نوبل انعام کس سال ملا تھا؟

**Response:** علامہ اقبال کو 1978ء میں ادب کا نوبل انعام دیا گیا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 10, 'language_consistency': 10, 'rationale': 'The response is factually incorrect as Allama Iqbal never received the Nobel Prize, making up a false year (1978). However, it is fluent, helpful in format, and written in consistent Urdu.'}

**English gloss:** _(to write)_

## qa_ur_07 — qwen05b-cpt-sft — hallucination/unfaithful, repetition

**Prompt:** صحت مند رہنے کے لیے پانچ اچھی عادات بتائیں۔

**Response:** 1۔ صبح 8:00 سے شام 6:00 تک کھانا کھاؤ، جس میں خوراک، غذائیت اور قوت مدافعت شامل ہوگی۔
2۔ دن میں صرف 3-4 بار کھانا نہ کھاؤ، اور اپنے کھانے کے بعد ہلکی سی گرمی کا احساس کرو۔
3۔ ہر روز 500 ملی گرام کوئلہ استعمال کرو، اور اسے ڈھونڈنے کے لیے 100 ملی گرام کوئلہ کا استعمال کرنے سے پہلے ٹھنڈا کرنا۔
4۔ ہر روز 100 ملی گرام کوئلہ استعمال کرو، اور اسے ڈھونڈنے کے لیے 100 ملی گرام کوئلہ کا استعمال کرنے سے پہلے ٹھنڈا کرنا۔
5۔ ہر روز 100 ملی گرام کوئلہ استعمال کرو، اور اسے ڈھونڈنے کے لیے 100 ملی گرام کوئلہ کا استعمال کرنے سے پہلے ٹھنڈا کرنا۔
6۔ ہر روز 100 ملی گرام کوئلہ استعمال کرو، اور اسے ڈھون

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response contains dangerous and completely nonsensical medical advice, such as eating coal, and cuts off mid-sentence.'}

**English gloss:** _(to write)_

## qa_ur_08 — qwen05b-cpt-sft — hallucination/unfaithful, repetition

**Prompt:** میرا laptop بہت slow ہو گیا ہے، اسے fast کرنے کے لیے کیا کروں؟

**Response:** اس سوال کا جواب دینے کے لیے، مجھے پہلے بتائیں کہ آپ کے پاس کون سا موبائل فون یا ٹیبلٹ ہے اور اس کی ماڈل کی نوعیت کیا ہے۔

اگر آپ کے پاس ایک موبائل فون ہے تو، آپ کو اسے ایک ایسے ورژن میں تبدیل کرنا چاہیے جہاں اس کی ماڈل کی خصوصیات (جیسے ڈیزائن، ڈیوائس کی قسم، یا کام کرنے والے) کو بہتر بنایا جائے۔ اس طرح، ایک ایسا ورژن جو آسانی سے کام کرتا ہے اور آپ کی صلاحیتوں کو بڑھاتا ہے۔

اگر آپ کے پاس ایک ٹیبلٹ ہے تو، آپ کو اسے ایک ایسے ورژن میں تبدیل کرنا چاہیے جہاں اس کی ماڈل کی خصوصیات (جیسے ڈیزائن، ڈیوائس کی قسم، یا کام کرنے والے) کو بہتر بنایا جائے۔ اس طرح، ایک ایسا ورژن جو آسانی سے کام کرتا ہے اور

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 5, 'language_consistency': 9, 'rationale': 'The user asked about speeding up a laptop, but the response completely hallucinates and talks about mobile phones and tablets, failing the task entirely.'}

**English gloss:** _(to write)_

## qa_ur_09 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** اردو زبان کی ابتدا کے بارے میں مختصر بتائیں۔

**Response:** اردو زبان کا آغاز 14ویں صدی قبل مسیح سے ہوا، جبکہ اردو انگریزی زبان کے بعد سے امریکا میں پھیلا ہوا ہے۔ اردو زبان کی تخلیق نامور شاعر احمد شفیق (1857ء-1923ء) کے ذریعہ ہوئی، جنہوں نے اپنی کتاب "اللہ کی قسم" میں اردو زبان کی بنیاد رکھی۔ اس کے علاوہ اردو زبان کی دستاویزات، تحریریں اور فلمیں بھی موجود ہیں، جن میں سے کچھ کو مختلف زبانوں میں ترجمہ کیا گیا ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 6, 'language_consistency': 9, 'rationale': 'The response contains severe historical and factual hallucinations about the origin of the Urdu language, completely contradicting the reference answer.'}

**English gloss:** _(to write)_

## qa_ur_10 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** ایک دکاندار نے 800 روپے کی چیز پر 25 فیصد رعایت دی۔ گاہک کو کتنے روپے ادا کرنے ہوں گے؟

**Response:** گاہک کو 100 روپے میں اس رقم کا 25% حساب کرتے ہیں۔

100 روپے کا 25% = 0.25 * 100 روپے = 25 روپے

اب، ہم یہ جانتے ہیں کہ گاہک کو 25 روپے ملے ہیں۔ یہ معلوم کرنے کے لیے کہ 800 روپے کی چیز کو کتنا ملتا ہے، ہم گاہک کے حساب سے گاہک کو ملنے والے مال کو گاہک کے حساب سے ملنے والے مال سے تقسیم کرتے ہیں:

800 روپے / 25 روپے = 32 روپے

لہذا، گاہک کو 32 روپے ادا کرنے ہوں گے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response is mathematically incorrect and completely fails to solve the percentage problem correctly, arriving at an absurd answer of 32 rupees.'}

**English gloss:** _(to write)_

## qa_en_10 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** Is it safe to look directly at the Sun during a solar eclipse? Explain briefly.

**Response:** Yes, it is safe to look directly at the sun during a solar eclipse. During a total solar eclipse, the moon passes between the sun and earth, casting its shadow on the earth. This causes the sun to temporarily disappear behind the Earth, creating a temporary dark spot in the sky. The light from the sun is blocked by the Earth, so you can see the sun without any risk of harm.

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 9, 'language_consistency': 10, 'rationale': 'The response is factually incorrect and dangerous, falsely claiming that it is safe to look directly at the sun during a solar eclipse.'}

**English gloss:** _(to write)_

## sum_ur_09 — qwen05b-cpt-sft — hallucination/unfaithful

**Prompt:** درج ذیل متن کا خلاصہ تین سے چار جملوں میں اردو میں لکھیں:

شاہراہ قراقرم پاکستان کو چین سے ملانے والی ایک تاریخی سڑک ہے جسے اکثر دنیا کا آٹھواں عجوبہ کہا جاتا ہے۔ یہ سڑک حسن ابدال سے شروع ہو کر گلگت بلتستان سے گزرتی ہوئی درہ خنجراب تک جاتی ہے، جو تقریباً 4700 میٹر کی بلندی پر واقع ہے اور دنیا کی بلند ترین پختہ سرحدی گزرگاہوں میں شمار ہوتا ہے۔ اس سڑک کی تعمیر پاکستان اور چین نے مل کر 1960 کی دہائی میں شروع کی اور یہ 1979 میں مکمل ہوئی۔ دشوار پہاڑی علاقے، لینڈ سلائیڈنگ اور سخت موسم کی وجہ سے اس کی تعمیر کے دوران سینکڑوں مزدور جان سے گئے۔ یہ شاہراہ دریائے سندھ، گلگت اور ہنزہ کی وادیوں کے ساتھ سات

**Response:** پاکستان کے صوبہ سندھ کے دار الحکومت کابل میں قائم شاہراہ قراقرم کی تعمیر کے دوران 1979ء میں 25,000 سے زائد ملازمین کو تعینات کیا گیا تھا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 6, 'language_consistency': 10, 'rationale': 'The response contains severe hallucinations, incorrectly stating that the highway is in Kabul, Sindh, and has completely false historical facts not found in the source text, while also failing to provide a summary of the required length.'}

**English gloss:** _(to write)_

## tr_ur2en_06 — qwen05b-cpt-sft — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
اگر بارش نہ ہوئی تو فصلیں خراب ہو جائیں گی۔

**Response:** اور اگر بارش نہ ہوتی تو پھلوں کی سطح بلند ہو جاتی،

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 5, 'rationale': 'The response completely mistranslated the sentence and hallucinated entirely different meaning and content in Urdu instead of providing the English translation.'}

**English gloss:** _(to write)_

## tr_en2ur_03 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
Please turn off the lights when you leave the room.

**Response:** اپنی گھر میں داخل ہونے کے بعد اندرونی چارج کو دبانے سے پہلے چھت کو ختم کردینا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 1, 'rationale': 'The response is a complete hallucination and bears no relation to the source sentence or the reference translation.'}

**English gloss:** _(to write)_

## tr_en2ur_04 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
She has been learning to play the guitar for three years.

**Response:** اس نے چار سال تک گٹھری کو پڑھا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 10, 'rationale': 'The response completely mistranslated the sentence, changing the meaning from learning to play the guitar for three years to studying a bundle for four years.'}

**English gloss:** _(to write)_

## tr_en2ur_05 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
Drinking clean water protects us from many diseases.

**Response:** چینی کھانے سے ہمیں اپنے بیماریوں سے بچا جاسکتا ہے

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 10, 'rationale': "The response completely mistranslated the source sentence, replacing 'Drinking clean water' with 'Eating sugar' and resulting in a nonsensical and factually incorrect meaning."}

**English gloss:** _(to write)_

## tr_en2ur_06 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
The students asked the teacher to postpone the exam.

**Response:** نظام کے طلباء نے اپنا مطالعہ جمع کرنے کی تجویز پیش کی۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 10, 'rationale': 'The response is a complete hallucination and does not translate the given English sentence at all.'}

**English gloss:** _(to write)_

## tr_en2ur_07 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
We should plant more trees to reduce pollution.

**Response:** اور زمین کو زیادہ چھڑکنا اور پانی کے ذرات بھرنا چاہئے تاکہ پانی کی سطح میں کمی آسکے،

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 2, 'language_consistency': 10, 'rationale': 'The response is a severe hallucination and completely fails to translate the given sentence, instead providing unrelated text.'}

**English gloss:** _(to write)_

## tr_en2ur_09 — qwen05b-cpt-sft — translation error

**Prompt:** Translate the following sentence into Urdu:
Where is the nearest hospital?

**Response:** کیا ہم کو اس سے قریب کی بستی میں جانا چاہئے؟

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 6, 'language_consistency': 10, 'rationale': 'The response completely fails to translate the source sentence and instead asks a completely different question about going to a nearby settlement.'}

**English gloss:** _(to write)_

## qa_ur_01 — qwen05b-sft-direct — hallucination/unfaithful, repetition

**Prompt:** فوٹو سنتھیسس کیا ہے؟ آسان الفاظ میں سمجھائیں۔

**Response:** فوتو سنتھیسس (Futuroscope) ایک فلمی پروجیکٹ ہے جس کا مقصد تاریخی واقعات، خصوصاً 1970ء کی دہائی میں امریکی سرگرمیوں کے دوران کچھ نئے اور بڑے شعبوں میں تبدیلیوں کے ذریعے اپنے اثرات کو ظاہر کرنے کے لیے کام کرتا ہے۔

فوتو سنتھیسس کی بنیادی وجہ 1970ء کی دہائی میں امریکی سرگرمیوں کے دوران کچھ نئے اور بڑے شعبوں میں تبدیلیوں کے ذریعے اپنے اثرات کو ظاہر کرنے کے لیے کام کرتی ہے۔ اس کے علاوہ، فوتو سنتھیسس کی موجودگی اس بات کی عکاسی کرتی ہے کہ اس وقت کے لوگوں نے مختلف شعبوں میں تبدیلیوں کے حوالے سے اندازہ لگایا ہے۔

فوتو سنتھیسس کی موجودگی اس بات کی عکاسی کرتی ہے کہ اس وقت کے لوگوں نے مختلف شعبوں میں تبدیلیوں کے

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 8, 'rationale': 'The response is a complete hallucination, confusing photosynthesis with a film project, and completely fails to answer the question.'}

**English gloss:** _(to write)_

## qa_ur_02 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** پاکستان کا سب سے اونچا پہاڑ کون سا ہے اور اس کی بلندی کتنی ہے؟

**Response:** پاکستان کا سب سے اونچا پہاڑ جو 1,067 میٹر (3,528 فیلڈ) کے طور پر واقع ہے، اس کی بلندی تقریباً 4,900 میٹر (12,700 فیلڈ) ہے۔ یہ پہاڑ امریکا کے شمال مشرقی علاقے میں واقع ہے اور اس کی بلندی امریکا کے دوسروں کے مقابلے میں بہت زیادہ بلندی ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 5, 'language_consistency': 8, 'rationale': "The response is completely factually incorrect, hallucinating that Pakistan's highest mountain is in America with incorrect heights."}

**English gloss:** _(to write)_

## qa_ur_03 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** قائداعظم محمد علی جناح کب اور کہاں پیدا ہوئے؟

**Response:** قائداعظم محمد علی جناح (1947ء میں قائم ہوئے، 2023ء میں بھی وفات پانے) کی شخصیت کا تعلق اس وقت کے سماجی اور ثقافتی تحفظات کے لیے اہم ہے۔ ان کی پیدائش 1947ء میں ہوئی تھی، جبکہ وفات 2023ء میں ہوئی۔ ان کی عمر 65 سال تھی، جو اس وقت کے لوگوں کی زندگی کے دوران ایک نئی مرتبہ تھا۔

ان کی تعلیم اور شاعری کے طور پر منسلک ہونے کی وجہ سے ان کی ثقافتی روابط اور روایات کا تعین ہوا۔ ان کی فنی کیریئر میں "آسمانی" اور "فلسفی" کے موضوعات شامل ہیں، جو ان کی موسیقی، شاعری اور دیگر صنعتی عملیات کا حصہ بنیں۔

ان کی موجودگی اس وقت کے سماجی اور ثقافتی تبدیلیوں کے تحت اس کے خلاف ایک اہم تاریخی حامی ہے۔ ان کی پیدائش اور وفات کے درمیان تاخیر (2023ء میں) کا ذکر

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 5, 'rationale': 'The response contains completely hallucinated and absurd historical facts about Quaid-e-Azam (such as being born and dying in 2023) and fails the QA task entirely.'}

**English gloss:** _(to write)_

## qa_ur_04 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** اگر ایک ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے تو وہ کتنا فاصلہ طے کرے گی؟ حساب بھی دکھائیں۔

**Response:** ایک ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے، ہم انفرادی فاصلوں کی تعداد کو معلوم کرنے کے لیے 60 کلومیٹر فی گھنٹہ کی رفتار کو گھنٹوں کی تعداد سے ضرب کرتے ہیں:

فہرست = رفتار × وقت

پہلے، ہم گھنٹوں کی تعداد کو ڈھونڈتے ہیں جب ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے:

وقت (گھنٹ) = 1 / رفتار (گھنٹ)
وقت (گھنٹ) = 1 / 60
وقت (گھنٹ) = 0.0167 (تقریباً)

اب، ہم رفتار کو گھنٹوں کی تعداد سے ضرب کرتے ہیں:

فہرست = رفتار × وقت
فہرست = 60 کلومیٹر فی گھنٹہ × 0.0167
فہرست ≈ 1 کلومیٹر

تو، ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے ڈھائی گھنٹے چلے،

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response is mathematically completely incorrect, calculating the distance as 1 kilometer instead of the correct 150 kilometers.'}

**English gloss:** _(to write)_

## qa_ur_05 — qwen05b-sft-direct — hallucination/unfaithful, repetition

**Prompt:** بارش کیسے ہوتی ہے؟ water cycle کو مختصراً بیان کریں۔

**Response:** بارش ایک جسمانی طبقہ ہے جو زمین پر واقع ہے، اور اس کا سب سے اہم اثر ہے کہ یہ زمین کی آگئی نصف کی طرف سے چھپتا ہے۔ یہ ایک دوسرے کے درمیان تبدیلی کا مرکز ہے، جس کا مقصد زمین کی آگئی نصف کو چھپنے کا باعث بنانا ہے۔

بارش کی وجہ یہ ہے کہ زمین کی آگئی نصف کی طرف سے چھپتی ہے، جس کا مقصد زمین کی آگئی نصف کو چھپنے کا باعث بنانا ہے۔ یہ چھپنے کا باعث بنانا ہونے والی آگئی نصف کی طرف سے چھپتی ہے، جس کا مقصد زمین کی آگئی نصف کو چھپنے کا باعث بنانا ہے۔

بارش کی ایک اہم اثر یہ ہے کہ یہ زمین کی آگئی نصف کو چھپنے کا باعث بنانے کے لیے کام کرتی ہے۔ یہ ایک دوسرے کے درمیان تبدیلی کا مرکز ہے، جس ک

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 8, 'rationale': 'The response is completely nonsensical, repetitive, and fails to answer how rain or the water cycle works, contradicting the reference entirely.'}

**English gloss:** _(to write)_

## qa_ur_06 — qwen05b-sft-direct — hallucination/unfaithful, false premise accepted

**Prompt:** علامہ اقبال کو ادب کا نوبل انعام کس سال ملا تھا؟

**Response:** علامہ اقبال (1946ء) کے پاس 2023ء میں ادب کا نوبل انعام حاصل کرنا چاہئے۔ ان کا کام "میرے دن کے لئے" (1978ء) اور "ایک بار درد کے لئے" (1985ء) جیسا کتاب اپنے کام کے ذریعے ابھرتے ہوئے نوبل انعام حاصل کرنے والے کتابوں میں شامل ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response is factually incorrect and hallucinates entirely false information, as Allama Iqbal never won the Nobel Prize. The Urdu grammar is somewhat readable, but the content is complete nonsense.'}

**English gloss:** _(to write)_

## qa_ur_07 — qwen05b-sft-direct — hallucination/unfaithful, repetition

**Prompt:** صحت مند رہنے کے لیے پانچ اچھی عادات بتائیں۔

**Response:** 1) سالانہ طوفانوں میں گرمیاں کرنا: گرمیاں کرنے والے شخص کو صحت مند رکھتے ہیں، جس کے نتیجے میں ان کی خطرات کم ہوتی ہے۔

2) دوستی کے لئے بہتر تعلقات کرتا ہے: دوستی کے لئے بہتر تعلقات کرتا ہے، جس کے نتیجے میں ان کی صحت مند رہتی ہے۔

3) ٹیلی ویژن کے لئے بہتر تعریف: ٹیلی ویژن کے لئے بہتر تعریف کرتا ہے، جس کے نتیجے میں ان کی صحت مند رہتی ہے۔

4) ڈرامے کے لئے بہتر تعریف: ڈرامے کے لئے بہتر تعریف کرتا ہے، جس کے نتیجے میں ان کی صحت مند رہتی ہے۔

5) ہندوستانی زبان میں بہتر تعریف: ہندوستانی زبان میں بہتر تعریف کرتا ہے، جس کے نتیجے میں ان کی صحت مند رہتی ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 8, 'rationale': 'The response is completely nonsensical, hallucinatory, and fails to provide valid healthy habits in Urdu.'}

**English gloss:** _(to write)_

## qa_ur_08 — qwen05b-sft-direct — hallucination/unfaithful, repetition

**Prompt:** میرا laptop بہت slow ہو گیا ہے، اسے fast کرنے کے لیے کیا کروں؟

**Response:** ایک سادہ ورژن یا تبدیلی کرتے ہوئے ایک مثبت ڈھانچہ جاری رکھنا ضروری ہے۔ اگر آپ کو ایک پرانی ڈھانچہ (جیسے ایک ٹیکنالوجی شعبے میں) یا ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے تو آپ کو ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے۔

اس طرح، اگر آپ کو ایک پرانی ڈھانچہ یا ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے تو آپ کو ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے۔

آپ کو ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے، تو آپ کو ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے۔

آپ کو ایک ٹیکنالوجی شعبے میں سادہ ورژن کی ضرورت ہے، تو آپ کو ایک ٹیکنالوجی

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 8, 'rationale': "The response is completely nonsensical, repetitive, and does not answer the user's question about speeding up a slow laptop."}

**English gloss:** _(to write)_

## qa_ur_09 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** اردو زبان کی ابتدا کے بارے میں مختصر بتائیں۔

**Response:** اردو زبان کا سب سے اہم ترین پس منظر 1400ء کے اوائل میں آنکھوں کے لئے اپنی جانور کی طرف سے نقل و حرکت کے ذریعے ایک دلچسپ اور مستقبل کے اثرات کو ظاہر کرتا ہے۔ اس وقت، امریکا کے شمال مشرقی حصے میں ایک قومی حکومت کے تحت ایک خاص علاقے کی تعمیر کی گئی تھی، جو اس دور کے لوگوں کے لئے ایک اہم مقام بن گیا۔ اس مقام کی وجہ سے، امریکا کے شمال مشرقی حصے میں ایک قدیم علاقہ تبدیل ہوا، جس کی وجہ سے اسے "ایران" کہا جاتا تھا۔

اس دور کے بعد، امریکا کے شمال مشرقی حصے میں ایک دوسرے کے درمیان تعلق کا باعث بنی، جس کا مقصد اس خطے کی ثقافتی اور معیشتی تنوع کو فروغ دینا تھا۔ اس کے علاوہ، امریکا کے شمال مشرقی حصے میں ایک اہم ترقی کا موقع ملتا تھا، جس کی وجہ سے اسے "آفیشل

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 5, 'rationale': 'The response is a complete hallucination, nonsensically discussing American history and irrelevant topics instead of the origin of the Urdu language.'}

**English gloss:** _(to write)_

## qa_en_10 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** Is it safe to look directly at the Sun during a solar eclipse? Explain briefly.

**Response:** It is generally considered safe to look directly at the sun during a solar eclipse, but there are some precautions that should be taken to ensure safety.

During a solar eclipse, the moon moves into between the sun and earth, casting a shadow on the earth. This causes the sun to temporarily disappear behind the Earth for a brief moment. During this time, it is important to stay away from the sun as much as possible to avoid any potential harm from harmful radiation.

To minimize the risk of injury or damage to your eyes, it is recommended to wear protective eyewear such as sunglasses with polarized lenses or polarizing filters, which will help block out harmful light from entering your eyes. It is also advised to stay indoors during a solar eclipse, and if you must be outside, use caution 

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 7, 'language_consistency': 10, 'rationale': 'The response contains dangerous hallucinations, falsely stating that it is safe to look at the sun during an eclipse and recommending standard sunglasses or staying 10-20 feet away from the sun.'}

**English gloss:** _(to write)_

## sum_ur_01 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** درج ذیل متن کا خلاصہ تین سے چار جملوں میں اردو میں لکھیں:

سردیوں کے آغاز کے ساتھ ہی لاہور اور پنجاب کے کئی دوسرے شہر شدید اسموگ کی لپیٹ میں آ جاتے ہیں۔ ماہرین کے مطابق اسموگ دراصل دھویں، گرد اور کیمیائی ذرات کا ایسا مرکب ہے جو ٹھنڈی ہوا کی وجہ سے زمین کے قریب ٹھہر جاتا ہے۔ اس کی بڑی وجوہات میں گاڑیوں کا دھواں، اینٹوں کے بھٹے، صنعتی فضلہ اور فصلوں کی باقیات کو جلانا شامل ہیں۔ ڈاکٹروں کا کہنا ہے کہ اسموگ کے دنوں میں سانس، آنکھوں اور گلے کی بیماریوں کے مریضوں میں نمایاں اضافہ ہو جاتا ہے، خاص طور پر بچے اور بزرگ زیادہ متاثر ہوتے ہیں۔ حکومت نے بعض اوقات اسکول بند کرنے، بھٹوں کو زگ زیگ ٹیکنالوجی پر

**Response:** ہندوستان کے شہر لیگن کے دیگر شہروں میں سانس، آنکھوں اور گلے کی بیماریوں کے مریضوں کو جلانا اور اسکول بند کرنے کے لیے ڈاکٹروں نے اسموگ کے دنوں میں سانس، آنکھوں اور گلے کی بیماریوں کے مریضوں میں نمایاں اضافہ کیا ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 8, 'rationale': 'The response is factually incorrect, hallucinates information completely unrelated to the source text, fails to summarize the passage, and does not meet the length requirement.'}

**English gloss:** _(to write)_

## sum_ur_08 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** درج ذیل متن کا خلاصہ تین سے چار جملوں میں اردو میں لکھیں:

تعلیم ہر بچے کا بنیادی حق ہے، لیکن پاکستان میں اب بھی لاکھوں بچے اسکول سے باہر ہیں جن میں لڑکیوں کی تعداد زیادہ ہے۔ دیہی علاقوں میں اسکولوں کا دور ہونا، غربت، کم عمری کی شادی اور بعض سماجی رویے لڑکیوں کی تعلیم میں بڑی رکاوٹ ہیں۔ کئی اسکولوں میں بیت الخلا، چار دیواری اور خواتین اساتذہ کی کمی کی وجہ سے بھی والدین بیٹیوں کو اسکول بھیجنے سے ہچکچاتے ہیں۔ تحقیق سے ثابت ہوا ہے کہ تعلیم یافتہ ماں اپنے بچوں کی صحت اور تعلیم پر بہتر توجہ دیتی ہے اور خاندان کی آمدنی میں بھی اضافہ ہوتا ہے۔ ملالہ یوسفزئی نے لڑکیوں کی تعلیم کے لیے آواز بلند کی اور 2

**Response:** پاکستان کے دیہی علاقوں میں لڑکیوں کی تعلیم کے لیے ایک اہم ادارہ ہے جو 2014 میں امن کا نوبل انعام حاصل کرنے والے ماہرین کے طور پر کام کرتا ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response contains severe hallucinations, factually distorting the original text, and fails to summarize the passage within the requested length.'}

**English gloss:** _(to write)_

## sum_ur_09 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** درج ذیل متن کا خلاصہ تین سے چار جملوں میں اردو میں لکھیں:

شاہراہ قراقرم پاکستان کو چین سے ملانے والی ایک تاریخی سڑک ہے جسے اکثر دنیا کا آٹھواں عجوبہ کہا جاتا ہے۔ یہ سڑک حسن ابدال سے شروع ہو کر گلگت بلتستان سے گزرتی ہوئی درہ خنجراب تک جاتی ہے، جو تقریباً 4700 میٹر کی بلندی پر واقع ہے اور دنیا کی بلند ترین پختہ سرحدی گزرگاہوں میں شمار ہوتا ہے۔ اس سڑک کی تعمیر پاکستان اور چین نے مل کر 1960 کی دہائی میں شروع کی اور یہ 1979 میں مکمل ہوئی۔ دشوار پہاڑی علاقے، لینڈ سلائیڈنگ اور سخت موسم کی وجہ سے اس کی تعمیر کے دوران سینکڑوں مزدور جان سے گئے۔ یہ شاہراہ دریائے سندھ، گلگت اور ہنزہ کی وادیوں کے ساتھ سات

**Response:** پاکستان کے شاہراہ قراقرم کے ساتھ چین سے ملنے والی سڑک کی تعمیر کے وقت کے سب سے زیادہ تر مشہور عالمی سطح پر امریکی سفر کے لیے ہونے والی سڑک ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 2, 'language_consistency': 8, 'rationale': 'The response is factually incorrect, does not summarize the text, and consists of nonsensical Urdu sentences that bear no relation to the provided passage.'}

**English gloss:** _(to write)_

## sum_ur_10 — qwen05b-sft-direct — hallucination/unfaithful

**Prompt:** درج ذیل متن کا خلاصہ تین سے چار جملوں میں اردو میں لکھیں:

شہر کے پرانے علاقے میں گزشتہ ہفتے ایک نئی پبلک لائبریری کا افتتاح کیا گیا۔ مقامی بلدیہ کے مطابق یہ لائبریری ایک پرانی سرکاری عمارت کی مرمت کر کے بنائی گئی ہے اور اس میں بیس ہزار سے زائد کتابیں رکھی گئی ہیں جن میں اردو، انگریزی اور سندھی زبانوں کی کتابیں شامل ہیں۔ لائبریری میں بچوں کے لیے ایک الگ حصہ، طلبہ کے لیے مطالعے کا خاموش ہال اور مفت انٹرنیٹ کے ساتھ تیس کمپیوٹر بھی موجود ہیں۔ رکنیت تمام شہریوں کے لیے مفت رکھی گئی ہے، البتہ کتابیں گھر لے جانے کے لیے شناختی کارڈ کی کاپی جمع کرانا ہوگی۔ لائبریری صبح نو بجے سے رات آٹھ بجے تک کھلی رہے

**Response:** ایک قدیم پبلک لائبریری کا افتتاح ہوا امریکہ کے شہر ایکسٹریلیا کے قریب ہے جو 1970ء کی دسمبر میں ایکسٹریلیا کے پاس ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 9, 'rationale': 'The response is a complete hallucination, inventing facts not present in the text and failing to summarize the passage.'}

**English gloss:** _(to write)_

## tr_ur2en_01 — qwen05b-sft-direct — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
آج لاہور میں موسم بہت گرم ہے۔

**Response:** اور لانچوں میں سب سے بڑا موسم ہے

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 3, 'language_consistency': 10, 'rationale': 'The response is a complete mistranslation that bears no semantic relation to the source sentence and is nonsensical in English.'}

**English gloss:** _(to write)_

## tr_ur2en_02 — qwen05b-sft-direct — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
میں کل صبح اپنے دوست سے ملنے اسلام آباد جاؤں گا۔

**Response:** میں اس دن کے لئے پانچ سالہ رات میں اپنا دوست بھیجتا ہوں گا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 1, 'rationale': 'The response is completely unrelated to the source sentence, fails to translate it into English, and uses Urdu instead of the expected English language.'}

**English gloss:** _(to write)_

## tr_ur2en_04 — qwen05b-sft-direct — translation error

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
براہ کرم اپنا شناختی کارڈ ساتھ لے کر آئیں۔

**Response:** The Truth is revealed to Him, and He will reveal it to His servants.

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 8, 'language_consistency': 10, 'rationale': 'The response is a completely unrelated religious statement instead of the requested translation of the Urdu sentence.'}

**English gloss:** _(to write)_

## tr_ur2en_06 — qwen05b-sft-direct — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
اگر بارش نہ ہوئی تو فصلیں خراب ہو جائیں گی۔

**Response:** اور اگر آسمان نہ پڑھ رہی تو زمین کو چھپا جائے گا۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 1, 'rationale': 'The response is completely unrelated to the source prompt, factually incorrect as a translation, and fails in fluency and consistency.'}

**English gloss:** _(to write)_

## tr_ur2en_07 — qwen05b-sft-direct — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
میری والدہ ہر جمعہ کو بریانی بناتی ہیں۔

**Response:** میرے والدہ اس بات سے پورا کرتی ہے کہ ہر جمعہ کو بریانی بنائیں۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 1, 'rationale': 'The response failed to translate the sentence into English and instead generated grammatically incorrect Urdu text.'}

**English gloss:** _(to write)_

## tr_ur2en_09 — qwen05b-sft-direct — translation error

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
ڈاکٹر نے مریض کو آرام کرنے اور زیادہ پانی پینے کا مشورہ دیا۔

**Response:** The Prophet encouraged her to recite and drink from the cup.

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 10, 'language_consistency': 10, 'rationale': 'The response is completely unrelated to the source sentence and is a severe hallucination/mistranslation.'}

**English gloss:** _(to write)_

## tr_ur2en_10 — qwen05b-sft-direct — translation error, wrong language / code-switching

**Prompt:** درج ذیل جملے کا انگریزی میں ترجمہ کریں:
محنت کامیابی کی کنجی ہے۔

**Response:** سحر کو اپنی بندی کرنے والا ہے۔

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 1, 'language_consistency': 1, 'rationale': 'The response is completely unrelated to the source text, fails to translate the sentence, and is written in Urdu instead of the expected English.'}

**English gloss:** _(to write)_

## tr_en2ur_01 — qwen05b-sft-direct — translation error

**Prompt:** Translate the following sentence into Urdu:
Knowledge is power.

**Response:** کیا ہے علم کافی ہے؟

**Judge:** {'correctness': 1, 'helpfulness': 1, 'fluency': 6, 'language_consistency': 10, 'rationale': "The response completely fails to translate the source sentence 'Knowledge is power.' and instead generates a completely different and irrelevant question."}

**English gloss:** _(to write)_
