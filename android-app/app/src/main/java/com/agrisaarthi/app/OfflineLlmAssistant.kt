package com.agrisaarthi.app

import android.content.Context
import android.os.Handler
import android.os.Looper
import org.pytorch.executorch.extension.llm.LlmModule
import org.pytorch.executorch.extension.llm.LlmCallback
import java.io.File
import java.util.concurrent.Executors

class OfflineLlmAssistant(context: Context) {

    private val modelDirectory =
        File(context.getExternalFilesDir(null), "models")

    private val modelFile =
        File(modelDirectory, "agrisaarthi_llama32_1b.pte")

    private val tokenizerFile =
        File(modelDirectory, "tokenizer.model")

    private val executor =
        Executors.newSingleThreadExecutor()

    private val mainHandler =
        Handler(Looper.getMainLooper())

    @Volatile
    private var llmModule: LlmModule? = null

    @Volatile
    var isReady: Boolean = false
        private set

    fun loadModel(
        onComplete: (Boolean, String) -> Unit
    ) {

        executor.execute {

            try {
                if (!modelDirectory.exists()) {
                    modelDirectory.mkdirs()
                }
                if (!modelFile.exists()) {
                    throw Exception(
                        "MODEL DEBUG\n" +
                                "Model path: ${modelFile.absolutePath}\n" +
                                "Model exists: ${modelFile.exists()}\n" +
                                "Tokenizer path: ${tokenizerFile.absolutePath}\n" +
                                "Tokenizer exists: ${tokenizerFile.exists()}\n" +
                                "Directory: ${modelDirectory.absolutePath}\n" +
                                "Files: ${modelDirectory.list()?.joinToString() ?: "NULL"}"
                    )
                }

                if (!tokenizerFile.exists()) {
                    throw Exception(
                        "TOKENIZER DEBUG\n" +
                                "Path: ${tokenizerFile.absolutePath}\n" +
                                "Exists: ${tokenizerFile.exists()}\n" +
                                "Can read: ${tokenizerFile.canRead()}\n" +
                                "Directory: ${modelDirectory.absolutePath}\n" +
                                "Directory readable: ${modelDirectory.canRead()}\n" +
                                "Files: ${modelDirectory.list()?.joinToString() ?: "NULL"}"
                    )
                }

                val module = LlmModule(
                    modelFile.absolutePath,
                    tokenizerFile.absolutePath,
                    0.7f
                )

                val status = module.load()

                if (status != 0) {
                    throw Exception(
                        "ExecuTorch model loading failed. Status: $status"
                    )
                }

                llmModule = module
                isReady = true

                mainHandler.post {
                    onComplete(
                        true,
                        "Offline AI model loaded successfully!"
                    )
                }

            } catch (e: Exception) {

                isReady = false

                mainHandler.post {
                    onComplete(
                        false,
                        "Model loading error: ${e.message}"
                    )
                }
            }
        }
    }

    fun generateAdvice(
        prompt: String,
        onToken: (String) -> Unit,
        onComplete: (String) -> Unit,
        onError: (String) -> Unit
    ) {

        executor.execute {

            try {

                val module = llmModule
                    ?: throw Exception("AI model is not loaded")

                val response = StringBuilder()

                val status = module.generate(
                    prompt,
                    128,
                    object : LlmCallback {

                        override fun onResult(token: String) {

                            response.append(token)

                            mainHandler.post {
                                onToken(token)
                            }
                        }

                        override fun onStats(stats: String) {

                            mainHandler.post {
                                onComplete(response.toString())
                            }
                        }
                    }
                )

                if (status != 0) {
                    throw Exception(
                        "Generation failed. Status: $status"
                    )
                }

            } catch (e: Exception) {

                mainHandler.post {
                    onError(
                        "AI generation error: ${e.message}"
                    )
                }
            }
        }
    }

    fun close() {

        executor.execute {
            try {
                llmModule?.resetNative()
                llmModule = null
                isReady = false
            } catch (_: Exception) {
            }
        }

        executor.shutdown()
    }
}