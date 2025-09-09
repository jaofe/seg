package com.jaofe.segmentationapp

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import coil.compose.rememberAsyncImagePainter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.torchvision.TensorImageUtils
import java.io.File
import java.io.FileOutputStream
import androidx.core.graphics.createBitmap
import androidx.core.graphics.set
import androidx.core.graphics.scale

const val TAG = "SegmentationApp"

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                PhotoAppScreen()
            }
        }
    }
}

@Composable
fun PhotoAppScreen(modifier: Modifier = Modifier) {
    var imageUri by remember { mutableStateOf<Uri?>(null) }
    var segmentedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var isProcessing by remember { mutableStateOf(false) }

    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()

    val module = remember {
        try {
            Module.load(assetFilePath(context, "unet_seg.pt")) // .pt file
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        imageUri = uri
        segmentedBitmap = null
        uri?.let {
            Log.d(TAG, "Imagem selecionada: $it")
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        imageUri?.let { uri ->
            Image(
                painter = rememberAsyncImagePainter(uri),
                contentDescription = "Selected Image",
                modifier = Modifier.size(250.dp),
                contentScale = ContentScale.Crop
            )
        } ?: Text("No image selected")

        // Show segmented image under original
        segmentedBitmap?.let { bitmap ->
            Spacer(modifier = Modifier.height(16.dp))
            Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = "Segmented Image",
                modifier = Modifier.size(250.dp),
                contentScale = ContentScale.Crop
            )
        }

        Spacer(modifier = Modifier.height(16.dp))

        Button(onClick = {
            if (imageUri == null) {
                photoPickerLauncher.launch(
                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                )
            } else {
                val uriCopy = imageUri
                val moduleCopy = module
                if (uriCopy != null && moduleCopy != null) {
                    isProcessing = true
                    Log.d(TAG, "Aplicando o modelo na imagem...")

                    coroutineScope.launch {
                        val bitmap = withContext(Dispatchers.IO) {
                            context.contentResolver.openInputStream(uriCopy)?.use { inputStream ->
                                BitmapFactory.decodeStream(inputStream)
                            }
                        } ?: return@launch

                        val scaledBitmap = bitmap.scale(128, 128, false)
                        val inputTensor = TensorImageUtils.bitmapToFloat32Tensor(
                            scaledBitmap,
                            floatArrayOf(0.0f, 0.0f, 0.0f),
                            floatArrayOf(1.0f, 1.0f, 1.0f)
                        )

                        val output = withContext(Dispatchers.IO) {
                            moduleCopy.forward(IValue.from(inputTensor)).toTensor()
                        }

                        Log.d(TAG, "Modelo aplicado! Saída tensor: ${output.shape().joinToString()}")
                        segmentedBitmap = tensorToMaskBitmap(output)
                        isProcessing = false
                    }
                }
            }
        }) {
            Text(
                when {
                    imageUri == null -> "Load Photo"
                    isProcessing -> "Processing..."
                    else -> "Segment Image"
                }
            )
        }
    }
}

// Converte tensor do modelo para bitmap colorido
fun tensorToMaskBitmap(output: Tensor): Bitmap {
    val scores = output.dataAsFloatArray
    val shape = output.shape() // [1, C, H, W]
    val channels = shape[1].toInt()
    val height = shape[2].toInt()
    val width = shape[3].toInt()

    val bitmap = createBitmap(width, height)

    for (y in 0 until height) {
        for (x in 0 until width) {
            var maxIdx = 0
            var maxVal = Float.NEGATIVE_INFINITY
            for (c in 0 until channels) {
                val idx = c * width * height + y * width + x
                val v = scores[idx]
                if (v > maxVal) {
                    maxVal = v
                    maxIdx = c
                }
            }
            val color = when (maxIdx) {
                0 -> 0xFF000000.toInt() // Fundo preto
                1 -> 0xFFFF0000.toInt() // Classe 1 (vermelho)
                2 -> 0xFF00FF00.toInt() // Classe 2 (verde)
                else -> 0xFFFFFFFF.toInt()
            }
            bitmap[x, y] = color
        }
    }
    return bitmap
}

// Copia arquivo dos assets para filesDir
fun assetFilePath(context: Context, assetName: String): String {
    val file = File(context.filesDir, assetName)
    if (!file.exists()) {
        context.assets.open(assetName).use { inputStream ->
            FileOutputStream(file).use { outputStream ->
                val buffer = ByteArray(4 * 1024)
                var read: Int
                while (inputStream.read(buffer).also { read = it } != -1) {
                    outputStream.write(buffer, 0, read)
                }
                outputStream.flush()
            }
        }
    }
    return file.absolutePath
}
