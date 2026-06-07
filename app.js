let modeloCNN;
const CLASSES = ['Non Demented', 'Very Mild Demented', 'Mild Demented', 'Moderate Demented'];
const resultadoDiv = document.getElementById('resultado');
const barrasDiv = document.getElementById('barrasProbabilidad');
const evalPanel = document.getElementById('evalPanel');
const loader = document.getElementById('loader');
const mriPreview = document.getElementById('mriPreview');

//  modelo entrenado de Colab en lugar de crearlo de cero
async function inicializarModelo() {
    try {
        resultadoDiv.innerText = "Cargando el cerebro entrenado de la IA...";
        
        // Cargar el modelo desde tu carpeta local modelo_web
        modeloCNN = await tf.loadLayersModel('./modelo_web/model.json');
        
        resultadoDiv.innerText = "¡IA lista y entrenada! Por favor sube una imagen.";
        console.log("Modelo cargado exitosamente");
        
    } catch (error) {
        resultadoDiv.innerHTML = `<span style="color: #ff4d4d;">Error al cargar: ${error.message}</span>`;
        console.error("Detalles del error:", error);
    }
}

// Lógica para capturar la imagen del usuario
document.getElementById('imageUpload').addEventListener('change', (evento) => {
    const file = evento.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        mriPreview.src = e.target.result;
        mriPreview.style.display = 'block';
        mriPreview.onload = () => clasificarImagen(mriPreview);
    };
    reader.readAsDataURL(file);
});

// Preprocesamiento, Inferencia y Visualización
async function clasificarImagen(imgElement) {
    if (!modeloCNN) return;

    loader.style.display = 'block';
    resultadoDiv.innerText = "Analizando...";
    barrasDiv.innerHTML = '';
    evalPanel.style.display = 'none';

    const { indiceGanador, probabilidades } = tf.tidy(() => {
        // Preprocesamiento
        const tensorImg = tf.browser.fromPixels(imgElement)
            .resizeBilinear([128, 128])
            .toFloat()
            .div(255.0)
            .expandDims(0);

        // Inferencia
        const predicciones = modeloCNN.predict(tensorImg);
        const arrayPredicciones = predicciones.dataSync(); 
        const maxProbIndex = predicciones.argMax(1).dataSync()[0];
        
        return {
            indiceGanador: maxProbIndex,
            probabilidades: arrayPredicciones
        };
    });

    loader.style.display = 'none';

    // Visualización
    const confianzaGanadora = (probabilidades[indiceGanador] * 100).toFixed(2);
    resultadoDiv.innerHTML = `
        <span style="color: #4db8ff;">Diagnóstico Principal:</span> ${CLASSES[indiceGanador]}<br>
        <span style="color: #888; font-size: 0.8em;">Confianza: ${confianzaGanadora}%</span>
    `;

    let htmlBarras = '<h3 style="margin-top:20px;">Probabilidades por clase:</h3>';
    probabilidades.forEach((prob, index) => {
        const porcentaje = (prob * 100).toFixed(2);
        htmlBarras += `
            <div class="bar-label">${CLASSES[index]} (${porcentaje}%)</div>
            <div class="bar-container">
                <div class="bar-fill" style="width: ${porcentaje}%;"></div>
            </div>
        `;
    });
    barrasDiv.innerHTML = htmlBarras;

    evalPanel.style.display = 'block';
}

// Iniciar la carga al abrir la página
window.onload = inicializarModelo;