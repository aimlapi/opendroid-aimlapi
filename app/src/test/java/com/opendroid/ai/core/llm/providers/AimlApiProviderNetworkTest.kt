package com.opendroid.ai.core.llm.providers

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import com.opendroid.ai.core.llm.LLMRequest
import com.opendroid.ai.core.llm.ModelFetchOutcome
import com.opendroid.ai.core.llm.ModelFetcher
import com.opendroid.ai.core.llm.ProviderRequestConfig
import com.opendroid.ai.core.security.CredentialStoreResult
import com.opendroid.ai.core.security.ProviderCredentialId
import com.opendroid.ai.core.security.ProviderCredentialRecoveryState
import com.opendroid.ai.core.security.ProviderCredentialStore
import com.opendroid.ai.data.models.ChatMessage
import com.opendroid.ai.data.repository.SettingsRepository
import com.opendroid.ai.di.AppModule
import java.net.InetAddress
import java.nio.file.Files
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.Dns
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/**
 * The AI/ML API key must only reach `api.aimlapi.com`. The provider and the
 * model fetcher are run against their real HTTPS URLs: DNS for the real host
 * and a second, foreign host resolves to loopback servers, and the app's own
 * OkHttp client is used so its redirect handling is what is under test.
 *
 * Robolectric supplies a real `org.json`, which the model list parser needs.
 */
@RunWith(RobolectricTestRunner::class)
class AimlApiProviderNetworkTest {

    private val serverCertificate = HeldCertificate.Builder()
        .addSubjectAlternativeName(AIMLAPI_HOST)
        .build()
    private val serverCertificates = HandshakeCertificates.Builder()
        .heldCertificate(serverCertificate)
        .build()
    private val clientCertificates = HandshakeCertificates.Builder()
        .addTrustedCertificate(serverCertificate.certificate)
        .build()

    /** Plays `api.aimlapi.com`. */
    private val aimlApi = MockWebServer().also {
        it.useHttps(serverCertificates.sslSocketFactory())
        it.start(InetAddress.getByName("127.0.0.1"), 0)
    }

    /** Any other host a response could point the client at. */
    private val foreign = MockWebServer().also { it.start(InetAddress.getByName("127.0.0.1"), 0) }

    private val client: OkHttpClient = AppModule.provideOkHttpClient().newBuilder()
        .sslSocketFactory(clientCertificates.sslSocketFactory(), clientCertificates.trustManager)
        .dns { hostname ->
            when (hostname) {
                AIMLAPI_HOST, FOREIGN_HOST -> listOf(InetAddress.getByName("127.0.0.1"))
                else -> Dns.SYSTEM.lookup(hostname)
            }
        }
        // Only the port differs from production: the loopback server cannot bind 443.
        .addInterceptor(
            Interceptor { chain ->
                val original = chain.request()
                val routed = if (original.url.host == AIMLAPI_HOST) {
                    original.newBuilder().url(original.url.newBuilder().port(aimlApi.port).build()).build()
                } else {
                    original
                }
                chain.proceed(routed)
            }
        )
        .build()

    private val apiKey = "aiml-test-0123456789abcdef"

    @After
    fun tearDown() {
        aimlApi.close()
        foreign.close()
    }

    @Test
    fun `a completion goes to api aimlapi com with the bearer key`() = runBlocking {
        aimlApi.enqueue(okResponse("""{"choices":[{"message":{"content":"pong"}}],"usage":{"total_tokens":7}}"""))

        val response = AimlApiProvider(client, newSettingsRepository()).complete(newRequest())

        assertEquals("pong", response.content)
        assertEquals(7, response.tokensUsed)
        assertEquals("AI/ML API", response.provider)
        val recorded = aimlApi.takeRequest()
        assertEquals("POST", recorded.method)
        assertEquals(AIMLAPI_HOST, recorded.url.host)
        assertEquals("/v1/chat/completions", recorded.target)
        assertEquals("Bearer $apiKey", recorded.headers["Authorization"])
        assertTrue(recorded.body?.utf8().orEmpty().contains("\"model\":\"openai/gpt-4o-mini\""))
    }

    @Test
    fun `a configured endpoint never receives the key`() = runBlocking {
        aimlApi.enqueue(okResponse("""{"choices":[{"message":{"content":"pong"}}]}"""))
        val request = newRequest().copy(
            providerConfig = ProviderRequestConfig(
                apiKey = apiKey,
                endpoint = "http://$FOREIGN_HOST:${foreign.port}/v1"
            )
        )

        AimlApiProvider(client, newSettingsRepository()).complete(request)

        assertEquals(AIMLAPI_HOST, aimlApi.takeRequest().url.host)
        assertEquals(0, foreign.requestCount)
    }

    @Test
    fun `a redirect to another host drops the key`() = runBlocking {
        aimlApi.enqueue(
            MockResponse.Builder()
                .code(307)
                .setHeader("Location", "http://$FOREIGN_HOST:${foreign.port}/v1/chat/completions")
                .build()
        )
        foreign.enqueue(okResponse("""{"choices":[{"message":{"content":"pong"}}]}"""))

        AimlApiProvider(client, newSettingsRepository()).complete(newRequest())

        assertEquals("Bearer $apiKey", aimlApi.takeRequest().headers["Authorization"])
        val redirected = foreign.takeRequest()
        assertEquals(FOREIGN_HOST, redirected.url.host)
        assertNull(redirected.headers["Authorization"])
    }

    @Test
    fun `the model list is read from api aimlapi com and keeps only chat models`() {
        aimlApi.enqueue(
            okResponse(
                """
                {"object":"list","data":[
                  {"id":"openai/gpt-4o-mini","type":"openai/chat-completions","info":{"name":"GPT-4o mini"}},
                  {"id":"vendor/image-model","type":"openai/image-generations"}
                ]}
                """.trimIndent()
            )
        )

        val outcome = runBlocking {
            ModelFetcher(client, newSettingsRepository(mapOf("AI/ML API" to apiKey))).fetchModels("AI/ML API")
        }

        assertTrue("Expected the model list to load, got $outcome", outcome is ModelFetchOutcome.Success)
        assertEquals(listOf("openai/gpt-4o-mini"), (outcome as ModelFetchOutcome.Success).models.map { it.id })
        val recorded = aimlApi.takeRequest()
        assertEquals(AIMLAPI_HOST, recorded.url.host)
        assertEquals("/v1/models", recorded.target)
        assertEquals("Bearer $apiKey", recorded.headers["Authorization"])
    }

    @Test
    fun `the model list redirected to another host drops the key`() {
        aimlApi.enqueue(
            MockResponse.Builder()
                .code(302)
                .setHeader("Location", "http://$FOREIGN_HOST:${foreign.port}/v1/models")
                .build()
        )
        foreign.enqueue(okResponse("""{"object":"list","data":[]}"""))

        runBlocking {
            ModelFetcher(client, newSettingsRepository(mapOf("AI/ML API" to apiKey))).fetchModels("AI/ML API")
        }

        assertEquals("Bearer $apiKey", aimlApi.takeRequest().headers["Authorization"])
        assertNull(foreign.takeRequest().headers["Authorization"])
    }

    @Test
    fun `the protocol pins the exact aimlapi host`() {
        assertEquals(AIMLAPI_HOST, AimlApiProtocol.CHAT_COMPLETIONS_URL.toHttpUrl().host)
        assertEquals("https", AimlApiProtocol.CHAT_COMPLETIONS_URL.toHttpUrl().scheme)
        assertEquals(AIMLAPI_HOST, AimlApiProtocol.MODELS_URL.toHttpUrl().host)
    }

    private fun okResponse(body: String) = MockResponse.Builder()
        .code(200)
        .setHeader("Content-Type", "application/json")
        .body(body)
        .build()

    private fun newRequest() = LLMRequest(
        systemPrompt = "you are a test",
        messages = listOf(ChatMessage("1", "hello", ChatMessage.Sender.USER)),
        model = "openai/gpt-4o-mini",
        providerConfig = ProviderRequestConfig(apiKey = apiKey, endpoint = "")
    )

    private fun newSettingsRepository(keys: Map<String, String> = emptyMap()) = SettingsRepository(
        dataStore = PreferenceDataStoreFactory.create(
            scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined),
            produceFile = {
                Files.createTempDirectory("opendroid-aimlapi-test")
                    .resolve("settings.preferences_pb")
                    .toFile()
            }
        ),
        providerCredentialStore = FixedKeyCredentialStore(keys),
        runStartupMigration = false
    )

    /** Hands back fixed keys and accepts writes without storing them. */
    private class FixedKeyCredentialStore(
        private val keys: Map<String, String>
    ) : ProviderCredentialStore {
        override val recoveryState: StateFlow<ProviderCredentialRecoveryState> =
            MutableStateFlow(ProviderCredentialRecoveryState.Ready)

        override fun read(credential: ProviderCredentialId): CredentialStoreResult<String?> =
            CredentialStoreResult.Success(null)

        override fun readProviderApiKeys(): CredentialStoreResult<Map<String, String>> =
            CredentialStoreResult.Success(keys)

        override fun write(credential: ProviderCredentialId, value: String): CredentialStoreResult<Unit> =
            CredentialStoreResult.Success(Unit)

        override fun remove(credential: ProviderCredentialId): CredentialStoreResult<Unit> =
            CredentialStoreResult.Success(Unit)

        override fun migrateLegacyCredentials(): CredentialStoreResult<Unit> =
            CredentialStoreResult.Success(Unit)

        override fun resetForReentry(): CredentialStoreResult<Unit> =
            CredentialStoreResult.Success(Unit)
    }

    private companion object {
        const val AIMLAPI_HOST = "api.aimlapi.com"
        const val FOREIGN_HOST = "foreign.invalid"
    }
}
