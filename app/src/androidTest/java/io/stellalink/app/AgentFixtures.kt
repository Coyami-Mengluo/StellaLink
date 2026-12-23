package io.stellalink.app

import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject

internal fun complexAgentRequest():JSONObject = InstrumentationRegistry.getInstrumentation().context.assets
    .open("agent-complex-request.json").bufferedReader(Charsets.UTF_8).use {JSONObject(it.readText())}
