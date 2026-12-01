import os
import gc
import json

import cv2
import imageio
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    AutoImageProcessor,
    Swin2SRForImageSuperResolution,
    pipeline,
)
from diffusers import AutoPipelineForImage2Image

# ---------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------
CARPETA_ENTRADA = "entrada"
CARPETA_SALIDA = "salida"

EXT_FOTOS = (".jpg", ".jpeg", ".png", ".webp")
EXT_VIDEOS = (".mp4", ".avi", ".mov", ".mkv")

USAR_GPU = torch.cuda.is_available()
DEVICE = "cuda" if USAR_GPU else "cpu"
DTYPE = torch.float16 if USAR_GPU else torch.float32

MAX_SEGUNDOS_VIDEO = 4   # solo procesamos los primeros segundos del video
SALTO_FRAMES = 2         # procesamos 1 de cada 2 frames (para que no tarde tanto)
PROMPT_ANIME = "anime style, studio ghibli, vibrant colors, detailed illustration"


# ---------------------------------------------------------------
# Funciones de apoyo
# ---------------------------------------------------------------
def liberar_memoria():
    """Libera la memoria de la GPU despues de usar un modelo."""
    gc.collect()
    if USAR_GPU:
        torch.cuda.empty_cache()


def ajustar_tamano(imagen, lado_max):
    """
    Reduce la imagen para que su lado mas grande mida como maximo lado_max,
    manteniendo la proporcion. Los lados quedan multiplos de 8
    (los modelos lo necesitan).
    """
    ancho, alto = imagen.size
    escala = min(lado_max / max(ancho, alto), 1.0)
    nuevo_ancho = max(8, int(ancho * escala) // 8 * 8)
    nuevo_alto = max(8, int(alto * escala) // 8 * 8)
    return imagen.resize((nuevo_ancho, nuevo_alto))


def frame_del_medio(ruta_video):
    """Saca el frame que esta a la mitad del video (para describirlo)."""
    cap = cv2.VideoCapture(ruta_video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No pude leer el video: {ruta_video}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV usa BGR, PIL usa RGB
    return Image.fromarray(frame)


def abrir_imagen(item):
    """Devuelve una imagen PIL: la foto, o el frame del medio si es video."""
    if item["tipo"] == "foto":
        imagen = Image.open(item["original"])
        imagen = ImageOps.exif_transpose(imagen)  # corrige fotos de celular rotadas
        return imagen.convert("RGB")
    return frame_del_medio(item["original"])


def listar_archivos():
    """Busca las fotos y videos de la carpeta de entrada."""
    items = []
    for nombre in sorted(os.listdir(CARPETA_ENTRADA)):
        ruta = os.path.join(CARPETA_ENTRADA, nombre)
        minusculas = nombre.lower()
        if minusculas.endswith(EXT_FOTOS):
            items.append({"nombre": nombre, "tipo": "foto", "original": ruta})
        elif minusculas.endswith(EXT_VIDEOS):
            items.append({"nombre": nombre, "tipo": "video", "original": ruta})
    return items


# ---------------------------------------------------------------
# Fase 1: describir (BLIP) y traducir (opus-mt)
# ---------------------------------------------------------------
def fase_descripciones(items):
    print("\n[Fase 1] Describiendo y traduciendo...")

    procesador = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(DEVICE)

    traductor = pipeline(
        "translation_en_to_es",
        model="Helsinki-NLP/opus-mt-en-es",
        device=0 if USAR_GPU else -1,
    )

    for item in items:
        imagen = abrir_imagen(item)

        entradas = procesador(imagen, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            salida = blip.generate(**entradas, max_new_tokens=40)
        descripcion_en = procesador.decode(salida[0], skip_special_tokens=True)

        descripcion_es = traductor(descripcion_en)[0]["translation_text"]

        item["descripcion_en"] = descripcion_en
        item["descripcion_es"] = descripcion_es
        print(f"  {item['nombre']}: {descripcion_en}  ->  {descripcion_es}")

    # ya no necesitamos estos modelos, liberamos memoria
    del blip, procesador, traductor
    liberar_memoria()


# ---------------------------------------------------------------
# Fase 2: mejorar calidad de las fotos (Swin2SR)
# ---------------------------------------------------------------
def fase_calidad(items):
    print("\n[Fase 2] Mejorando la calidad de las fotos...")

    nombre_modelo = "caidas/swin2SR-classical-sr-x2-64"
    procesador = AutoImageProcessor.from_pretrained(nombre_modelo)
    modelo = Swin2SRForImageSuperResolution.from_pretrained(nombre_modelo).to(DEVICE)

    for item in items:
        if item["tipo"] != "foto":
            continue  # los videos no pasan por esta fase

        # reducimos primero a 512 px para que el modelo no se quede sin memoria
        imagen = ajustar_tamano(abrir_imagen(item), 512)

        entradas = procesador(imagen, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            resultado = modelo(**entradas).reconstruction  # imagen al doble de tamano

        # convertimos el tensor de salida a una imagen normal
        arreglo = resultado.squeeze().float().cpu().clamp(0, 1).numpy()
        arreglo = np.moveaxis(arreglo, 0, -1)          # (C, H, W) -> (H, W, C)
        arreglo = (arreglo * 255).round().astype(np.uint8)

        nombre_base = os.path.splitext(item["nombre"])[0]
        ruta = os.path.join(CARPETA_SALIDA, f"{nombre_base}_calidad.png")
        Image.fromarray(arreglo).save(ruta)
        item["calidad"] = ruta
        print(f"  {item['nombre']} -> {ruta}")

    del modelo, procesador
    liberar_memoria()


# ---------------------------------------------------------------
# Fase 3: estilo anime (SDXL-Turbo img2img)
# ---------------------------------------------------------------
def estilo_anime(pipe, imagen):
    """Convierte una imagen PIL a estilo anime."""
    # usamos siempre la misma semilla para que los frames de un video
    # se parezcan entre si y no parpadee tanto
    generador = torch.Generator(device=DEVICE).manual_seed(42)
    resultado = pipe(
        prompt=PROMPT_ANIME,
        image=imagen,
        strength=0.5,            # que tanto se aleja de la imagen original
        num_inference_steps=2,
        guidance_scale=0.0,      # SDXL-Turbo se usa sin guidance
        generator=generador,
    )
    return resultado.images[0]


def video_a_anime(pipe, ruta_entrada, ruta_salida):
    """Aplica el estilo anime frame por frame y guarda un video nuevo."""
    cap = cv2.VideoCapture(ruta_entrada)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    max_frames = int(fps * MAX_SEGUNDOS_VIDEO)

    # fps / SALTO_FRAMES porque nos saltamos frames: asi el video dura igual
    escritor = imageio.get_writer(
        ruta_salida, fps=fps / SALTO_FRAMES, codec="libx264", macro_block_size=None
    )

    numero_frame = 0
    while numero_frame < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if numero_frame % SALTO_FRAMES == 0:
            imagen = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imagen = ajustar_tamano(imagen, 512)
            frame_anime = estilo_anime(pipe, imagen)
            escritor.append_data(np.array(frame_anime))
        numero_frame += 1

    cap.release()
    escritor.close()


def fase_anime(items):
    print("\n[Fase 3] Aplicando estilo anime (fotos y videos)...")

    pipe = AutoPipelineForImage2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=DTYPE,
        variant="fp16" if USAR_GPU else None,
    ).to(DEVICE)

    for item in items:
        nombre_base = os.path.splitext(item["nombre"])[0]

        if item["tipo"] == "foto":
            imagen = ajustar_tamano(abrir_imagen(item), 512)
            resultado = estilo_anime(pipe, imagen)
            ruta = os.path.join(CARPETA_SALIDA, f"{nombre_base}_anime.png")
            resultado.save(ruta)
        else:
            ruta = os.path.join(CARPETA_SALIDA, f"{nombre_base}_anime.mp4")
            video_a_anime(pipe, item["original"], ruta)

        item["anime"] = ruta
        print(f"  {item['nombre']} -> {ruta}")

    del pipe
    liberar_memoria()


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
def main():
    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    items = listar_archivos()
    if not items:
        print(f"No encontre fotos ni videos en la carpeta '{CARPETA_ENTRADA}'.")
        return

    print(f"Usando: {DEVICE}")
    print(f"Archivos encontrados: {len(items)}")

    fase_descripciones(items)
    fase_calidad(items)
    fase_anime(items)

    with open(os.path.join(CARPETA_SALIDA, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print("\nListo. Ahora corre: python app.py")


if __name__ == "__main__":
    main()