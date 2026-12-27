# facemask-web — إخفاء الوجوه فالفيديو (ويب)

صفحة وحدة ثابتة (GitHub Pages): https://mim797.github.io/facemask-web/

- كلش يخدم فالمتصفح تاع التليفون: MediaPipe Tasks Vision (BlazeFace short-range) → بوكس الوجه فكل فريم → تمويه/بشرة بلون الوجه داخل بيضوي بحافة ناعمة → تتبّع زمني (EMA) → تسجيل الـcanvas + الصوت بـMediaRecorder → MP4 إلا دعم المتصفح، وإلا WebM.
- `blaze_face_short_range.tflite` (MediaPipe, Apache-2.0) يتزّد للريبو بـworkflow `fetch-model` (و إلا الصفحة تحمّلو من storage.googleapis.com).
- النسخة الدقيقة (حدود الوجه بالبكسل، BiSeNet) راهي فـ APK: Mim797/facemask-android و برنامج البيسي facemask-opt.
