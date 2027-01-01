/*
 * Copyright (C) 2025 AxionOS
 *
 * SPDX-License-Identifier: Apache-2.0
 */

package co.aospa.sense.util

import android.util.Log
import java.nio.ByteBuffer
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory

/** An interpreter together with the GPU delegate it runs on, or null when it runs on the CPU. */
class ModelInterpreter(
    val interpreter: Interpreter,
    private val gpuDelegate: GpuDelegate?,
) : AutoCloseable {

    val usesGpu: Boolean
        get() = gpuDelegate != null

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
    }
}

object GpuDelegateHelper {
    private const val TAG = "GpuDelegateHelper"

    /**
     * Loads [model] on the GPU, or on the CPU with [cpuThreads] threads if the GPU cannot run it.
     *
     * Creating the delegate does not show whether the GPU can run a model. That is only known once
     * the interpreter has been built with it.
     */
    fun createInterpreter(model: ByteBuffer, cpuThreads: Int): ModelInterpreter {
        var delegate: GpuDelegate? = null
        try {
            delegate = createGpuDelegate()
            val options = Interpreter.Options().addDelegate(delegate)
            return ModelInterpreter(Interpreter(model, options), delegate)
        } catch (e: Exception) {
            Log.w(TAG, "GPU unavailable for this model, using the CPU: ${e.message}")
            delegate?.close()
        }

        val options = Interpreter.Options().setNumThreads(cpuThreads)
        return ModelInterpreter(Interpreter(model, options), null)
    }

    private fun createGpuDelegate(): GpuDelegate {
        val options = CompatibilityList().use { compatList ->
            if (compatList.isDelegateSupportedOnThisDevice) {
                compatList.bestOptionsForThisDevice
            } else {
                GpuDelegateFactory.Options()
            }
        }
        // The OpenGL backend only runs on the thread that created it, while the models are
        // created and used on different threads.
        options.setForceBackend(GpuDelegateFactory.Options.GpuBackend.OPENCL)
        return GpuDelegate(options)
    }
}
