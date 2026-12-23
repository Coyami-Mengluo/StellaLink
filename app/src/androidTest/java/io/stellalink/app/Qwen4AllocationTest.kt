package io.stellalink.app

import android.os.ParcelFileDescriptor
import android.system.Os
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Qwen4AllocationTest {
    private val model=Model("fixture","qwen4.gguf",22*GiB,GiB,1048576,25600,40,2048,256,8,2*MiB,29,
        layerBudget=GiB,archCode=12,chatCode=10,splitCode=6,recurrentBytes=100*MiB,kvLayers=10,
        q4KvBytes=20480,q4PoolBytes=2560,q4PoolSize=32,q4WorkspaceBytes=16*MiB)
    private val memory=Memory(8*GiB,16*GiB,300*MiB,80*GiB,0,false)
    private val config=Config(context=4096,cacheMiB=256,kvMode=KvMode.RAM)
    private fun store(tokens:Int)=model.q4KvBytes*tokens+model.q4PoolBytes*(tokens/model.q4PoolSize)

    @Test fun modesUseIdenticalCheckedNativeLayout() {
        val ram=model.allocation(config,memory)
        val disk=model.allocation(config.copy(kvMode=KvMode.STORAGE),memory)
        assertTrue(ram.fits && disk.fits)
        assertEquals(0L,ram.storageBytes)
        assertEquals(store(4096),disk.storageBytes)
        assertEquals(store(4096),ram.base-disk.base)
        val dynamic=32L*4096+8L*(4096/32)
        assertEquals(model.shared+model.recurrentBytes+8*model.slice+384*MiB+model.q4WorkspaceBytes+dynamic,disk.base)
        assertEquals(ram,model.allocation(config.copy(kvMode=KvMode.AUTO),memory))
        assertEquals(KvMode.STORAGE,config.copy(kvMode=KvMode.STORAGE).forModel(model).kvMode)
        assertEquals(0,config.copy(gpu=3,kvMode=KvMode.STORAGE).forModel(model).gpu)
    }

    @Test fun automaticStorageCannotBypassRamOrDiskBudget() {
        val full=config.copy(context=0,cacheMiB=-1)
        assertFalse(model.allocation(full,memory).fits)
        val auto=model.allocation(full.copy(kvMode=KvMode.AUTO),memory)
        assertTrue(auto.fits)
        assertEquals(store(model.maxContext),auto.storageBytes)
        assertTrue(auto.base>model.shared+model.recurrentBytes)
        assertTrue(auto.needed<=memory.usable)
        assertFalse(model.allocation(full.copy(kvMode=KvMode.AUTO),memory.copy(storage=MiB)).fits)
        assertFalse(model.allocation(full.copy(kvMode=KvMode.STORAGE),memory.copy(available=GiB)).fits)
        assertFalse(model.allocation(config.copy(kvMode=KvMode.STORAGE),memory.copy(low=true)).fits)
    }

    @Test fun storageReserveAndPartialPoolsAreExact() {
        for(tokens in listOf(64,65,95,96,97,4096)) {
            val c=config.copy(context=tokens,kvMode=KvMode.STORAGE)
            val exact=memory.copy(storage=store(tokens)+512*MiB)
            assertTrue(model.allocation(c,exact).fits)
            assertFalse(model.allocation(c,exact.copy(storage=exact.storage-1)).storageFits)
            assertEquals(store(tokens),model.allocation(c,exact).storageBytes)
        }
    }

    @Test fun cacheShrinksWithoutPretendingStateWasOffloaded() {
        val disk=config.copy(kvMode=KvMode.STORAGE,cacheMiB=2048)
        val base=model.allocation(disk,memory).base
        val tight=memory.copy(available=memory.available-memory.usable+base+64*MiB)
        val plan=model.allocation(disk,tight)
        assertTrue(plan.fits)
        assertEquals(64,plan.cacheMiB)
        assertEquals(base,plan.base)
        assertFalse(model.allocation(disk,tight.copy(available=tight.available-65*MiB)).fits)
    }

    @Test fun staleAndInvalidMetadataFailClosed() {
        val old=model.json()
        while(old.length()>24) old.remove(24)
        val legacy=Model.parse(old)
        assertEquals(0L,legacy.q4KvBytes)
        assertTrue(legacy.needsInspection)
        assertFalse(legacy.qwen4StorageReady)
        assertNotNull(legacy.allocation(config.copy(kvMode=KvMode.STORAGE),memory).issue)
        assertFalse(legacy.allocation(config,memory).fits)
        assertEquals(model,Model.parse(model.json()))
        assertFalse(model.needsInspection)
        for(bad in listOf(model.copy(q4PoolSize=0),model.copy(q4KvBytes=0),
            model.copy(q4PoolBytes=Long.MAX_VALUE),model.copy(q4WorkspaceBytes=0),
            model.copy(slice=Long.MAX_VALUE),model.copy(shared=Long.MAX_VALUE),
            model.copy(recurrentBytes=-1))) {
            assertFalse(bad.allocation(config.copy(kvMode=KvMode.STORAGE),memory).fits)
        }
        val excessive=model.copy(perToken=(1L shl 40)+2*model.q4PoolBytes,q4KvBytes=1L shl 40)
        assertNotNull(excessive.allocation(config.copy(context=64,kvMode=KvMode.STORAGE),memory).issue)
    }

    @Test fun optionalNativeInspectionFieldsRemainBackwardsCompatible() {
        val fields=LongArray(25)
        fields[0]=22*GiB;fields[1]=GiB;fields[2]=1048576;fields[3]=25600
        fields[4]=40;fields[5]=2048;fields[6]=256;fields[7]=8;fields[8]=2*MiB
        fields[11]=GiB;fields[12]=12;fields[13]=10;fields[14]=6
        fields[18]=100*MiB;fields[19]=10
        fields[21]=20480;fields[22]=2560;fields[23]=32;fields[24]=16*MiB
        assertTrue(Model.inspected("fixture","qwen4.gguf",fields).qwen4StorageReady)
        assertFalse(Model.inspected("fixture","qwen4.gguf",fields.copyOf(21)).qwen4StorageReady)
        assertFalse(Model.inspected("fixture","qwen4.gguf",fields.copyOf().apply{this[23]=(1L shl 32)+32}).qwen4StorageReady)
        val settings=config.copy(kvMode=KvMode.STORAGE)
        assertEquals(settings,settings.json().profile())
    }

    @Test fun scratchIsAnonymousWritableAndRemovedOnFailure() {
        val app=InstrumentationRegistry.getInstrumentation().targetContext
        val library=Library(app)
        fun files()=app.cacheDir.list().orEmpty().filter{it.startsWith("stella-kv-")}.toSet()
        val before=files()
        library.withScratch(true) { fd ->
            ParcelFileDescriptor.fromFd(fd).use { duplicate ->
                val stat=Os.fstat(duplicate.fileDescriptor)
                assertEquals(0L,stat.st_nlink)
                assertEquals(0L,stat.st_size)
                val bytes=byteArrayOf(1,2,3,4)
                assertEquals(bytes.size,Os.pwrite(duplicate.fileDescriptor,bytes,0,bytes.size,0))
                assertEquals(4L,Os.fstat(duplicate.fileDescriptor).st_size)
            }
        }
        assertEquals(before,files())
        assertTrue(runCatching {library.withScratch(true) {error("test exception")}}.isFailure)
        assertEquals(before,files())
        library.withScratch(false) {assertEquals(-1,it)}
    }
}
