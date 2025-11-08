# app_streamlit.py - Building Classification Streamlit App (Transfer Learning Model)
import os
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

# ================================================================
# ✅ يجب أن تكون أول أوامر Streamlit في الصفحة
# ================================================================
st.set_page_config(page_title="Building Classification (MobileNetV2)", page_icon="🏛️", layout="centered")

# ================================================================
# ✅ إعداد المسارات
# ================================================================
# تم تحديث اسم النموذج ليتوافق مع النموذج النهائي المصحح
MODEL_NAME = "building_classifier_final_v2.h5"
# يفضل وضع ملف النموذج (building_classifier_final_v2.h5) في نفس مجلد app.py
MODEL_PATH = os.path.join(os.path.dirname(__file__), MODEL_NAME) 

IMAGE_SIZE = (128, 128)
CLASS_NAMES = ['Classic', 'Modern']

# ================================================================
# ✅ تحميل النموذج
# ================================================================
model = None

if os.path.exists(MODEL_PATH):
    try:
        # يجب تثبيت مكتبة h5py لتحميل نماذج .h5: pip install h5py
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        st.success(f"✅ تم تحميل النموذج بنجاح من:\n{MODEL_PATH}")
    except Exception as e:
        st.error(f"❌ فشل تحميل النموذج. تأكد من تثبيت h5py: {e}")
        st.stop()
else:
    st.error(f"❌ لم يتم العثور على ملف النموذج: {MODEL_NAME}. تأكد من وضعه في نفس مجلد app.py.")
    st.stop()

# ================================================================
# ✅ دالة تجهيز الصورة (Preprocessing)
# ملاحظة: النموذج الجديد (MobileNetV2) لا يحتاج إلى إعادة تطبيع (Rescaling)
# لأن طبقة Rescaling(1./255) موجودة داخل النموذج نفسه.
# ================================================================
def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize(IMAGE_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    
    # إضافة بُعد (Batch Dimension) ليتوافق مع متطلبات النموذج (1, 128, 128, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    # لا حاجة للقسمة على 255 هنا، لأن طبقة Rescaling موجودة كأول طبقة في النموذج
    return img_array

# ================================================================
# ✅ واجهة Streamlit
# ================================================================
st.title("🏛️ تطبيق تصنيف المباني باستخدام MobileNetV2")
st.markdown("### نموذج الذكاء الاصطناعي لتمييز **المباني الكلاسيكية** و **الحديثة**")

uploaded_file = st.file_uploader("📸 قم برفع صورة مبنى للتصنيف", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file)
        st.image(img, caption="📷 الصورة المرفوعة", use_column_width=True)

        if st.button("🔍 تصنيف الصورة"):
            st.write("⏳ جاري التحليل...")
            
            # تجهيز الصورة
            processed_img = preprocess_image(img)
            
            # التنبؤ
            predictions = model.predict(processed_img)
            
            # استخراج النتيجة
            predicted_index = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100

            st.subheader("✅ النتيجة:")
            st.write(f"**الفئة المتوقعة:** {CLASS_NAMES[predicted_index]}")
            st.write(f"**نسبة الثقة:** {confidence:.2f}%")

            # عرض النتائج في رسم بياني
            st.bar_chart(
                {
                    "Classic": [float(predictions[0][0])],
                    "Modern": [float(predictions[0][1])]
                }
            )
    except Exception as e:
        st.error(f"حدث خطأ أثناء معالجة الصورة: {e}")
else:
    st.info("⬆️ يرجى رفع صورة لتصنيفها.")

# ================================================================
# ✅ تذييل الصفحة
# ================================================================
st.markdown("---")
st.caption("🚀 مشروع تصنيف المباني باستخدام نموذج MobileNetV2 - Streamlit واجهة تفاعلية")
