package io.stellalink.app

import android.content.Intent
import android.net.Uri
import android.os.ParcelFileDescriptor
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File

internal fun showIsolatedApp() {
    val ins=InstrumentationRegistry.getInstrumentation()
    val app=ins.targetContext
    if(app.packageName!="io.stellalink.app.tooltest") return
    ins.runOnMainSync {
        app.startActivity(Intent(app,MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP))
    }
}

/** Use a previously imported model, or one read-only input copied by the
 * explicit isolated test run. No all-files permission or data reset. */
internal fun phoneFixture():Model {
    val ins=InstrumentationRegistry.getInstrumentation()
    val app=ins.targetContext
    val lib=Library(app)
    val name="Qwen3-0.6B-Q8_0.gguf"
    lib.models().firstOrNull {it.file==name}?.let{return it}
    check(app.packageName.endsWith(".tooltest") &&
        InstrumentationRegistry.getArguments().getString("tool_fixture")=="yes") {"Import $name first"}
    val copy=File(app.cacheDir,name)
    if(copy.length()!=639446688L) {
        val fd=ins.uiAutomation.executeShellCommand("cat /sdcard/Download/StellaLink/$name")
        ParcelFileDescriptor.AutoCloseInputStream(fd).use { input->
            copy.outputStream().use {output->input.copyTo(output,1024*1024)}
        }
        check(copy.length()==639446688L) {"Expected the Qwen3 0.6B Q8_0 fixture in Download/StellaLink"}
    }
    val uri=Uri.fromFile(copy).toString()
    return lib.withFile(uri) { Model.inspected(uri,name,Native.inspect(it.fd)) }
}
