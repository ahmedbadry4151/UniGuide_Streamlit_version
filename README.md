# نظام RAG لإرشاد القبول في جامعة جنوب الوادي (الحكومية والأهلية)
# SVU & SVNU Bilingual Admissions RAG System

نظام RAG متكامل (6 مراحل مطابقة للمخطط):
1. **Load Docs** (`rag/stage1_loader.py`): تحميل ملفات JSON الخاصة بجامعة جنوب الوادي الأهلية (SVNU) والحكومية (SVU) ومسارات Study in Egypt.
2. **Chunk** (`rag/stage2_chunker.py`): تقسيم النصوص مع الحفاظ على سياق الكلية ونوع الجامعة ونوع الطالب في كل Chunk.
3. **Embed** (`rag/stage3_embedder.py`): يدعم وضعين:
   - **الوضع الخفيف بدون موديل (افتراضي على جهازك `ALLOW_MODEL_DOWNLOAD=false`)**: يقرأ الـ chunks المفهرسة مباشرة من `chroma_db/` دون تحميل أي موديل تضمين ضخم (1.1 GB).
   - **الوضع المتجهي الكامل**: عند وجود الموديل المحلي في `models/multilingual-e5-base` (كما في Lightning AI) يستخدم `intfloat/multilingual-e5-base`.
4. **Index** (`rag/stage4_indexer.py`): حفظ الفهرس (Vector Index) بشكل دائم داخل **ChromaDB** في `chroma_db/`.
5. **Retrieve** (`rag/stage5_retriever.py`): استرجاع أقرب الـ chunks مع فلتر عتبة التشابه (`MIN_SIMILARITY_SCORE`) لمنع الإجابات خارج البيانات.
6. **Generate** (`rag/stage6_generator.py`): توليد الإجابة عبر **Google AI Studio (Gemini API)** مع Prompt صارم:
   - سؤال بالإنجليزية ← إجابة بالإنجليزية.
   - سؤال بالعربية ← إجابة بالعربية مع ترجمة المحتوى الإنجليزي بدقة.
   - الالتزام التام بالبيانات المرفقة فقط، وإذا لم توجد الإجابة يرجع: `"أنا لا أجد ما أريد قوله لك"`.

---

## 1. وضع مفتاح Google AI Studio API
افتح ملف `.env` وضع مفتاحك من [Google AI Studio](https://aistudio.google.com/apikey):

```env
GEMINI_API_KEY=ضع_مفتاح_API_هنا
GEMINI_MODEL=gemini-2.5-flash
```

*(يمكنك أيضاً إرسال المفتاح مع كل طلب في الهيدر `X-Gemini-API-Key` عند استدعاء الـ Endpoint.)*

---

## 2. التشغيل على Lightning AI
الفهرس (`chroma_db/`) والموديل (`models/multilingual-e5-base/`) جاهزان ومحفوظان بالفعل على Lightning Studio:

```bash
cd /teamspace/studios/this_studio/svu_rag
./start_server.sh
```

- التوثيق التفاعلي (Swagger UI): `http://localhost:8000/docs`
- في Lightning Studio يمكنك فتح **Port 8000** من قائمة **Ports / API** للحصول على رابط عام تستخدمه في أي برنامج أو تطبيق آخر.

---

## 3. التحميل والتشغيل على جهازك (Windows / Local)
يمكنك تحميل مجلد `svu_rag` كاملاً (أو ملف `svu_rag_bundle.tar.gz`) من Lightning Studio:

```bash
scp -r s_01m8aae052c5ayy7v059s6959x@ssh.lightning.ai:/teamspace/studios/this_studio/svu_rag .
```
*(مع استثناء `.venv` الخاص بـ Linux إذا أردت تحميل Bundle أخف عبر `svu_rag_bundle.tar.gz`)*

على جهازك:
1. تأكد من وجود Python 3.10–3.12.
2. أنشئ بيئة وثبت المكتبات (أو شغّل `start_server.bat` مباشرة):
   ```powershell
   cd svu_rag
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-lite.txt
   ```
3. ضع `GEMINI_API_KEY` في `.env`.
4. شغّل السيرفر:
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```
   *(لن يحتاج إلى تحميل الموديل الضخم أو إعادة بناء ChromaDB Index لأن `chroma_db/` موجود وجاهز مع المشروع بحجم أقل من 2 MB!)*

لمزيد من التفاصيل عن الواجهة الجديدة راجع قسم **واجهة الاختبار (Streamlit)** بالأسفل.

---

## 3.1 واجهة الاختبار (Streamlit UI)

تم تحويل الواجهة الأمامية من HTML/CSS/JS إلى تطبيق **Streamlit** في `test_ui/streamlit_app.py`:

- فحص حالة السيرفر عبر `GET /health` مع عرض عدد الـ Chunks والموديل وحالة مفتاح Gemini.
- إرسال الطلبات إلى `POST /ask` أو `POST /retrieve` مع كل الفلاتر الاختيارية (`university_type`, `student_type`, `top_k`, `min_similarity`, والـ `X-Gemini-API-Key`).
- عرض الإجابة والمصادر المسترجعة مع درجة التشابه، بالإضافة إلى الـ JSON الخام وأمر `curl` المكافئ وتبويب إحصائيات الفهرس (`GET /stats`).
- أمثلة سريعة، وواجهة عربية RTL كاملة.

**التشغيل السريع** (يشغّل الـ API تلقائياً في الخلفية إذا لم يكن يعمل):

```powershell
start_ui.bat
```

أو يدوياً:

```bash
streamlit run test_ui/streamlit_app.py
```

---

## 3.2 النشر على Streamlit Community Cloud

التطبيق جاهز للنشر مباشرة من هذا الـ repo على [share.streamlit.io](https://share.streamlit.io):

1. ارفع المشروع إلى GitHub (تم بالفعل مع `origin`).
2. من [share.streamlit.io](https://share.streamlit.io) اضغط **New app** واختر:
   - **Repository**: `ahmedbadry4151/UniGuide_Streamlit_version`
   - **Branch**: `main`
   - **Main file path**: `test_ui/streamlit_app.py`
3. من **Advanced settings** اختر Python **3.11** أو **3.12**، ثم اضغط **Deploy**.
4. بعد النشر افتح **Settings → Secrets** وأضف:

   ```toml
   GEMINI_API_KEY = "مفتاح_Google_AI_Studio"
   ```

   (بدونه يعمل الاسترجاع والفلترة عادي، لكن توليد الإجابة عبر Gemini يحتاج المفتاح.)

**ملاحظات مهمة للاستقرار على Cloud:**

- التطبيق يعمل في وضع **auto**: إذا لم يجد سيرفر API يعمل، يشغّل البايبلاين **داخل التطبيق نفسه** (in-process)، لذلك لا تحتاج استضافة FastAPI منفصلة على Cloud. يمكنك تغيير ذلك من مفتاح «طريقة التشغيل».
- تأكد أن `chroma_db/` موجود في الـ repo (هو مضمّن بالفعل) لأنه يحتوي الفهرس الجاهز.
- `requirements.txt` يحتوي فقط المتطلبات الخفيفة المطلوبة للتشغيل السحابي. الموديل المحلي للـ embeddings اختياري عبر `requirements-full.txt`.
- `.env` و `.streamlit/secrets.toml` غير مرفوعين إلى الـ repo للأمان.

---

## 4. استخدام الـ Endpoints من أي برنامج آخر

### `POST /ask`
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟"}'
```

مثال Python:
```python
import requests

resp = requests.post(
    "http://localhost:8000/ask",
    json={"question": "How do I apply to Faculty of Engineering (SVU) as a regular student?"},
)
print(resp.json()["answer"])
```

### `POST /retrieve`
لاسترجاع الـ chunks فقط بدون استدعاء Gemini:
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "كلية الحاسبات جامعة جنوب الوادي الأهلية", "top_k": 3}'
```

### `GET /health` و `GET /stats`
لفحص حالة الـ Index والموديل والإحصائيات.
