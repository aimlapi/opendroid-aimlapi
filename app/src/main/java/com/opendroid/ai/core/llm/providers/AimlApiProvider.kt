package com.opendroid.ai.core.llm.providers

import com.google.gson.Gson
import com.opendroid.ai.core.llm.*
import com.opendroid.ai.core.llm.error.ProviderErrorDetail
import com.opendroid.ai.core.llm.error.toSafeProviderException
import com.opendroid.ai.data.repository.SettingsRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import javax.inject.Inject
import javax.inject.Singleton

/**
 * AI/ML API is an OpenAI-compatible gateway to models from many vendors. Like
 * OpenRouter, its host is fixed in code: the key is only ever sent to
 * [AimlApiProtocol.BASE_URL], never to a user-configured endpoint.
 */
@Singleton
class AimlApiProvider @Inject constructor(
    private val client: OkHttpClient,
    private val settingsRepository: SettingsRepository
) : LLMProvider {

    override val name: String = AimlApiProtocol.PROVIDER_NAME
    override val availableModels: List<String> = listOf(AimlApiProtocol.DEFAULT_MODEL)

    private val gson = Gson()
    private val mediaType = "application/json; charset=utf-8".toMediaType()

    override suspend fun complete(request: LLMRequest): LLMResponse {
        val config = settingsRepository.llmConfig.first()
        val apiKey = request.providerConfig?.apiKey?.takeIf { it.isNotBlank() }
            ?: config.apiKeys[name]?.takeIf { it.isNotBlank() }
            ?: throw IllegalStateException("API Key for $name is not set.")

        val startTime = System.currentTimeMillis()

        val selectedModel = request.model?.takeIf { it.isNotBlank() } ?: AimlApiProtocol.DEFAULT_MODEL

        val requestBodyMap = mutableMapOf<String, Any>(
            "model" to selectedModel,
            "messages" to request.messages.toOpenAIMessages(request.systemPrompt),
            "temperature" to request.temperature,
            "max_tokens" to request.maxTokens
        )
        if (request.responseFormat == ResponseFormat.JSON) {
            requestBodyMap["response_format"] = mapOf("type" to "json_object")
        }

        val httpRequest = Request.Builder()
            .url(AimlApiProtocol.CHAT_COMPLETIONS_URL)
            .header("Authorization", "Bearer $apiKey")
            .post(gson.toJson(requestBodyMap).toRequestBody(mediaType))
            .build()

        return withContext(Dispatchers.IO) {
            client.newCall(httpRequest).execute().use { response ->
                if (!response.isSuccessful) {
                    throw response.toSafeProviderException(
                        provider = ProviderErrorDetail.Provider.AIMLAPI,
                        request = request,
                        knownSecrets = listOf(apiKey)
                    )
                }
                val responseBody = response.body.string()
                if (responseBody.isBlank()) throw IOException("Empty response body from $name")
                val completion = ProviderResponseParser.openAiChatCompletion(responseBody, name, selectedModel)

                LLMResponse(
                    content = completion.content,
                    tokensUsed = completion.tokensUsed,
                    model = selectedModel,
                    provider = name,
                    latencyMs = System.currentTimeMillis() - startTime
                )
            }
        }
    }

    override fun streamComplete(request: LLMRequest): Flow<String> = flow {
        val response = complete(request)
        val words = response.content.split(" ")
        for ((index, word) in words.withIndex()) {
            emit(if (index == words.lastIndex) word else "$word ")
            kotlinx.coroutines.delay(50)
        }
    }

    override suspend fun isAvailable(): Boolean {
        val config = settingsRepository.llmConfig.first()
        return !config.apiKeys[name].isNullOrBlank()
    }
}

/** Wire-level constants shared by chat requests and model discovery. */
internal object AimlApiProtocol {
    const val PROVIDER_NAME = "AI/ML API"

    /**
     * Seed until the live list arrives: a low-cost chat model that supports
     * JSON output, tools and vision, served under a stable family id.
     */
    const val DEFAULT_MODEL = "openai/gpt-4o-mini"
    const val BASE_URL = "https://api.aimlapi.com/v1"
    const val CHAT_COMPLETIONS_URL = "$BASE_URL/chat/completions"
    const val MODELS_URL = "$BASE_URL/models"

    /** `/models` mixes image, video, speech and Anthropic-shaped endpoints with chat ones. */
    const val CHAT_MODEL_TYPE = "openai/chat-completions"
}
