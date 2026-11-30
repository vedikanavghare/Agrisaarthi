package com.agrisaarthi.app

import android.os.Bundle
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Spinner
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var interpreter: Interpreter
    private lateinit var classNames: List<String>

    private lateinit var offlineAssistant: OfflineLlmAssistant

    private lateinit var imageView: ImageView
    private lateinit var resultText: TextView
    private lateinit var selectButton: Button
    private lateinit var languageSpinner: Spinner
    private lateinit var adviceButton: Button
    private lateinit var adviceText: TextView

    private val imagePicker = 100

    private var selectedDisease = ""
    private var selectedConfidence = 0f
    private var selectedLanguage = "English"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imagePreview)
        resultText = findViewById(R.id.txtResult)
        selectButton = findViewById(R.id.btnSelectImage)
        languageSpinner = findViewById(R.id.languageSpinner)
        adviceButton = findViewById(R.id.btnAiAdvice)
        adviceText = findViewById(R.id.txtAdvice)

        setupLanguageSelector()

        selectButton.setOnClickListener {
            selectImage()
        }

        adviceButton.setOnClickListener {
            generateLlamaAdvice()
        }

        adviceButton.isEnabled = false
        offlineAssistant = OfflineLlmAssistant(this)

        adviceText.text = "Loading offline AI model..."

        offlineAssistant.loadModel { success, message ->
            runOnUiThread {
                if (success) {
                    adviceText.text = "Offline AI assistant ready! Tap Generate AI Agricultural Advice."
                    adviceButton.isEnabled = true
                } else {
                    adviceText.text = "$message\nRule-based advisory remains available."
                    adviceButton.isEnabled = false
                }
            }
        }

        try {
            interpreter = Interpreter(loadModel())

            classNames = assets.open("labels/class_names.txt")
                .bufferedReader()
                .readLines()

            resultText.text =
                "Model ready! Select a crop image to begin diagnosis."

        } catch (e: Exception) {
            resultText.text = "Model loading error: ${e.message}"
            selectButton.isEnabled = false
        }
    }

    private fun setupLanguageSelector() {

        val languages = listOf(
            "English",
            "मराठी",
            "हिंदी"
        )

        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            languages
        )

        adapter.setDropDownViewResource(
            android.R.layout.simple_spinner_dropdown_item
        )

        languageSpinner.adapter = adapter

        languageSpinner.setSelection(0)

        languageSpinner.onItemSelectedListener =
            object : android.widget.AdapterView.OnItemSelectedListener {

                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?,
                    view: android.view.View?,
                    position: Int,
                    id: Long
                ) {
                    selectedLanguage = languages[position]
                }

                override fun onNothingSelected(
                    parent: android.widget.AdapterView<*>?
                ) {}
            }
    }

    private fun loadModel(): ByteBuffer {

        val bytes = assets.open("models/agrisaarthi_model.tflite")
            .readBytes()

        return ByteBuffer.allocateDirect(bytes.size).apply {
            order(ByteOrder.nativeOrder())
            put(bytes)
            rewind()
        }
    }

    private fun selectImage() {

        val intent = Intent(Intent.ACTION_GET_CONTENT).apply {
            type = "image/*"
        }

        startActivityForResult(intent, imagePicker)
    }

    @Deprecated("Deprecated in Android API")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)

        if (requestCode == imagePicker &&
            resultCode == RESULT_OK
        ) {

            val uri = data?.data ?: return

            val bitmap = contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it)
            } ?: return

            imageView.setImageBitmap(bitmap)

            predictDisease(bitmap)
        }
    }

    private fun predictDisease(bitmap: Bitmap) {

        try {

            resultText.text = "Analyzing crop image..."

            adviceButton.isEnabled = false
            adviceText.text = "Diagnosis-based advice will appear here."

            val resized = Bitmap.createScaledBitmap(
                bitmap,
                224,
                224,
                true
            )

            val input = ByteBuffer.allocateDirect(
                1 * 224 * 224 * 3 * 4
            ).order(ByteOrder.nativeOrder())

            for (y in 0 until 224) {

                for (x in 0 until 224) {

                    val pixel = resized.getPixel(x, y)

                    input.putFloat((pixel shr 16 and 0xFF).toFloat())

                    input.putFloat((pixel shr 8 and 0xFF).toFloat())

                    input.putFloat((pixel and 0xFF).toFloat())
                }
            }

            input.rewind()

            val output = Array(1) {
                FloatArray(classNames.size)
            }

            interpreter.run(input, output)

            val index = output[0].indices.maxByOrNull {
                output[0][it]
            } ?: return

            selectedConfidence = output[0][index] * 100f
            selectedDisease = classNames[index]

            val prediction = selectedDisease
                .replace("___", " - ")
                .replace("_", " ")

            resultText.text = """
                DIAGNOSIS RESULT

                Crop condition:
                $prediction

                Confidence score:
                ${String.format(Locale.US, "%.2f", selectedConfidence)}%

                ${
                if (selectedConfidence < 70f)
                    "Low confidence. Please capture another clear image."
                else
                    "Please verify the result with local agricultural guidance."
            }
            """.trimIndent()

            adviceButton.isEnabled = true

            resized.recycle()

        } catch (e: Exception) {

            resultText.text = "Prediction error: ${e.message}"
        }
    }
    private fun generateLlamaAdvice() {

        if (selectedDisease.isEmpty()) {
            adviceText.text = "Please diagnose a crop image first."
            return
        }

        if (selectedConfidence < 70f) {
            generateOfflineAdvice()
            return
        }

        val language = when (selectedLanguage) {
            "मराठी" -> "Marathi"
            "हिंदी" -> "Hindi"
            else -> "English"
        }

        val disease = selectedDisease
            .replace("___", " - ")
            .replace("_", " ")

        val prompt = """
        You are AgriSaarthi, an offline agricultural assistant.

        Detected disease: $disease
        Confidence: ${selectedConfidence}%

        Respond in $language.

        Explain:
        1. Disease symptoms.
        2. Possible causes.
        3. Immediate management.
        4. Prevention methods.
        5. When to consult an agricultural expert.

        Use simple language for farmers.
        Do not invent chemical dosages.
        Keep the response concise.
    """.trimIndent()

        adviceButton.isEnabled = false
        adviceText.text = "Generating offline AI advice..."

        offlineAssistant.generateAdvice(
            prompt = prompt,

            onToken = { token ->
                adviceText.append(token)
            },

            onComplete = { response ->
                adviceText.text = """
                AGRISAARTHI AI ADVISORY

                $response

                Note: Verify treatment recommendations with a local agricultural expert.
            """.trimIndent()

                adviceButton.isEnabled = true
            },

            onError = { error ->
                adviceText.text =
                    "AI generation failed: $error\nUsing basic advisory."

                generateOfflineAdvice()
                adviceButton.isEnabled = true
            }
        )
    }
    private fun generateOfflineAdvice() {

        if (selectedDisease.isEmpty()) {
            adviceText.text = "Please diagnose a crop image first."
            return
        }

        if (selectedConfidence < 70f) {

            adviceText.text = when (selectedLanguage) {

                "मराठी" ->
                    "विश्वास पातळी कमी आहे. कृपया पानाचा स्पष्ट फोटो घ्या आणि कृषी तज्ज्ञांचा सल्ला घ्या."

                "हिंदी" ->
                    "विश्वास स्तर कम है। कृपया पत्ती की स्पष्ट तस्वीर लें और कृषि विशेषज्ञ से सलाह लें।"

                else ->
                    "Prediction confidence is low. Capture a clearer leaf image and consult an agricultural expert."
            }

            return
        }

        val disease = selectedDisease.lowercase(Locale.ROOT)

        val isHealthy =
            disease.contains("healthy")

        val advice = when {

            isHealthy -> when (selectedLanguage) {

                "मराठी" ->
                    """
                    पिकाची स्थिती निरोगी दिसत आहे.

                    • नियमितपणे पिकाची पाहणी करा.
                    • योग्य पाणी व्यवस्थापन ठेवा.
                    • संतुलित खतांचा वापर करा.
                    • रोगाची लक्षणे दिसल्यास पुन्हा तपासणी करा.
                    """.trimIndent()

                "हिंदी" ->
                    """
                    फसल स्वस्थ दिखाई दे रही है।

                    • फसल का नियमित निरीक्षण करें।
                    • उचित सिंचाई बनाए रखें।
                    • संतुलित उर्वरकों का उपयोग करें।
                    • नए लक्षण दिखने पर दोबारा जांच करें।
                    """.trimIndent()

                else ->
                    """
                    The crop appears healthy.

                    • Monitor the crop regularly.
                    • Maintain proper irrigation.
                    • Use balanced nutrients.
                    • Check again if new symptoms appear.
                    """.trimIndent()
            }

            disease.contains("rust") ||
                    disease.contains("blight") ||
                    disease.contains("spot") ||
                    disease.contains("mildew") ||
                    disease.contains("rot") ||
                    disease.contains("mosaic") ||
                    disease.contains("virus") ||
                    disease.contains("bacterial") -> when (selectedLanguage) {

                "मराठी" ->
                    """
                    रोगाची संभाव्य लक्षणे आढळली आहेत.

                    • बाधित पानांचे निरीक्षण करा.
                    • शक्य असल्यास बाधित भाग वेगळे करा.
                    • पानांवर जास्त वेळ ओलावा राहू देऊ नका.
                    • शेतात स्वच्छता ठेवा.
                    • योग्य उपचारासाठी कृषी अधिकारी किंवा तज्ज्ञांचा सल्ला घ्या.
                    """.trimIndent()

                "हिंदी" ->
                    """
                    संभावित रोग के लक्षण दिखाई दिए हैं।

                    • प्रभावित पत्तियों की जांच करें।
                    • संभव हो तो प्रभावित हिस्सों को अलग करें।
                    • पत्तियों पर लंबे समय तक नमी न रहने दें।
                    • खेत में स्वच्छता बनाए रखें।
                    • उचित उपचार के लिए कृषि विशेषज्ञ से सलाह लें।
                    """.trimIndent()

                else ->
                    """
                    Possible disease symptoms detected.

                    • Inspect affected leaves carefully.
                    • Remove severely affected plant material where appropriate.
                    • Avoid prolonged leaf wetness.
                    • Maintain field hygiene.
                    • Consult an agricultural expert for suitable treatment.
                    """.trimIndent()
            }

            disease.contains("caterpillar") ||
                    disease.contains("worm") ||
                    disease.contains("pest") ||
                    disease.contains("mite") ||
                    disease.contains("aphid") ||
                    disease.contains("borer") -> when (selectedLanguage) {

                "मराठी" ->
                    """
                    कीड प्रादुर्भावाची संभाव्य लक्षणे आहेत.

                    • पानांच्या खालच्या बाजूची तपासणी करा.
                    • अळ्या आणि किडींचे निरीक्षण करा.
                    • बाधित भागांचे निरीक्षण करून नोंद ठेवा.
                    • योग्य नियंत्रणासाठी कृषी तज्ज्ञांचा सल्ला घ्या.
                    """.trimIndent()

                "हिंदी" ->
                    """
                    संभावित कीट प्रकोप के लक्षण हैं।

                    • पत्तियों की निचली सतह की जांच करें।
                    • इल्ली और कीटों का निरीक्षण करें।
                    • प्रभावित हिस्सों की निगरानी करें।
                    • उचित नियंत्रण के लिए कृषि विशेषज्ञ से सलाह लें।
                    """.trimIndent()

                else ->
                    """
                    Possible pest damage detected.

                    • Inspect the underside of leaves.
                    • Look for larvae and insects.
                    • Monitor affected areas.
                    • Consult an agricultural expert about suitable pest management.
                    """.trimIndent()
            }

            else -> when (selectedLanguage) {

                "मराठी" ->
                    "पिकाच्या लक्षणांचे निरीक्षण करा. योग्य व्यवस्थापनासाठी कृषी तज्ज्ञांचा सल्ला घ्या."

                "हिंदी" ->
                    "फसल के लक्षणों का निरीक्षण करें। उचित प्रबंधन के लिए कृषि विशेषज्ञ से सलाह लें।"

                else ->
                    "Monitor the crop symptoms and consult an agricultural expert for appropriate management."
            }
        }

        adviceText.text = """
            OFFLINE AGRICULTURAL ADVISORY

            Detected condition:
            ${selectedDisease.replace("___", " - ").replace("_", " ")}

            $advice

            Note: This is general guidance, not a confirmed treatment prescription.
        """.trimIndent()
    }

    override fun onDestroy() {

        if (::interpreter.isInitialized) {
            interpreter.close()
        }

        super.onDestroy()
    }
}