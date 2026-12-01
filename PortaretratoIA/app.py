import json
import gradio as gr

RUTA_METADATA = "salida/metadata.json"
SEGUNDOS_POR_ARCHIVO = 6

# Cargamos la lista de archivos procesados
with open(RUTA_METADATA, encoding="utf-8") as f:
    items = json.load(f)

# Que campo del metadata corresponde a cada version
VERSIONES = {
    "Original": "original",
    "Mejorada": "calidad",   # solo existe en fotos
    "Anime": "anime",
}


def mostrar(indice, version):
    """Devuelve (imagen, video, texto) para el archivo que toca mostrar."""
    item = items[indice]
    clave = VERSIONES[version]

    # si no existe esa version (ej. "Mejorada" en un video), mostramos el original
    ruta = item.get(clave, item["original"])

    texto = f"### {item['nombre']}\n{item['descripcion_es']}"

    if item["tipo"] == "foto":
        return (
            gr.update(value=ruta, visible=True),
            gr.update(value=None, visible=False),
            texto,
        )
    else:
        return (
            gr.update(value=None, visible=False),
            gr.update(value=ruta, visible=True),
            texto,
        )


def siguiente(indice, version):
    nuevo = (indice + 1) % len(items)
    return (nuevo, *mostrar(nuevo, version))


def anterior(indice, version):
    nuevo = (indice - 1) % len(items)
    return (nuevo, *mostrar(nuevo, version))


def pausar_o_reanudar(automatico):
    """Prende o apaga el cambio automatico de archivo."""
    return gr.Timer(active=automatico)


with gr.Blocks(title="Portaretrato Digital con IA") as demo:
    gr.Markdown("# 🖼️ Portaretrato Digital con IA")

    indice = gr.State(0)  # posicion del archivo que se esta mostrando

    with gr.Row():
        version = gr.Radio(
            choices=list(VERSIONES.keys()),
            value="Anime",
            label="Versión que quieres ver",
        )
        automatico = gr.Checkbox(value=True, label="Cambiar automáticamente")

    imagen = gr.Image(label="Foto", visible=True, interactive=False)
    video = gr.Video(label="Video", visible=False, autoplay=True, interactive=False)
    descripcion = gr.Markdown()

    with gr.Row():
        boton_anterior = gr.Button("⬅️ Anterior")
        boton_siguiente = gr.Button("Siguiente ➡️")

    # Timer: cada X segundos ejecuta "siguiente"
    timer = gr.Timer(SEGUNDOS_POR_ARCHIVO, active=True)

    salidas = [indice, imagen, video, descripcion]

    timer.tick(siguiente, [indice, version], salidas)
    boton_siguiente.click(siguiente, [indice, version], salidas)
    boton_anterior.click(anterior, [indice, version], salidas)
    automatico.change(pausar_o_reanudar, automatico, timer)

    # Cuando cambias la version, se vuelve a mostrar el mismo archivo
    version.change(mostrar, [indice, version], [imagen, video, descripcion])

    # Al abrir la pagina mostramos el primer archivo
    demo.load(mostrar, [indice, version], [imagen, video, descripcion])


if __name__ == "__main__":
    demo.launch(allowed_paths=["salida", "entrada"])