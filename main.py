import os
import asyncio
import fitz  # PyMuPDF
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging
import math
import base64  # <--- ADICIONADO para Base64

# --- Configuração ---
# Margens e filtros para processamento de imagens
HEADER_MARGIN_PERCENT = 10.0
FOOTER_MARGIN_PERCENT = 5.0
MIN_IMAGE_WIDTH = 50
MIN_IMAGE_HEIGHT = 50
CENTERING_TOLERANCE_PERCENT = 20.0

# Configurações de segurança e performance
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
MAX_PDF_SIZE_MB = int(os.getenv("MAX_PDF_SIZE_MB", "10"))
MAX_PDF_SIZE = MAX_PDF_SIZE_MB * 1024 * 1024

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="PDF Image Extractor API - v7 (Base64 Output)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("API inicializada")

# --- Função Auxiliar para BBox ---
def get_bbox_tuple(bbox_input):
    # ... (código da função get_bbox_tuple permanece o mesmo) ...
    coords = None
    if isinstance(bbox_input, fitz.Rect):
        try:
            if hasattr(bbox_input, 'tl') and hasattr(bbox_input, 'br'):
                coords = (bbox_input.tl.x, bbox_input.tl.y, bbox_input.br.x, bbox_input.br.y)
            elif hasattr(bbox_input, 'x0'):
                coords = (bbox_input.x0, bbox_input.y0, bbox_input.x1, bbox_input.y1)
            else:
                logger.warning(f"Formato de fitz.Rect não reconhecido: {bbox_input}")
                return None
        except Exception as e_rect:
            logger.warning(f"Erro ao acessar coordenadas de fitz.Rect {bbox_input}: {e_rect}")
            return None

    elif isinstance(bbox_input, (tuple, list)) and len(bbox_input) == 4:
        try:
            coords = tuple(float(coord) for coord in bbox_input)
        except (ValueError, TypeError):
            logger.warning(f"Não foi possível converter bbox tupla/lista para floats: {bbox_input}")
            return None
    else:
        return None

    if coords and all(map(math.isfinite, coords)):
        return coords
    else:
        logger.warning(f"Coordenadas inválidas (infinitas/NaN?) ou None: {coords}")
        return None

# --- Processamento do PDF ---
def process_pdf(pdf_bytes: bytes, filename: str):
    final_ordered_blocks = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        logger.info(f"PDF aberto. Número de páginas: {len(doc)}")

        for page_num, page in enumerate(doc):
            page_index = page_num + 1
            logger.info(f"Processando página {page_index}/{len(doc)}")
            page_rect = page.rect
            page_elements = []

            # --- 1. Coletar Blocos de Texto ---
            text_page = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT | fitz.TEXTFLAGS_WORDS)
            for block in text_page.get("blocks", []):
                if block["type"] == 0:  # Texto
                    bbox_tuple = get_bbox_tuple(block.get("bbox"))
                    if not bbox_tuple:
                        logger.warning(f"P{page_index} - Bloco de texto ignorado por falta de bbox válido.")
                        continue
                    block_text = ""
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            block_text += span.get("text", "") + " "
                    block_text = " ".join(block_text.split())
                    if block_text:
                        page_elements.append({
                            "type": "text", "bbox": bbox_tuple, "value": block_text
                        })

            # --- 2. Coletar Informações de Imagem ---
            image_list = page.get_images(full=True)
            logger.info(f"P{page_index} - Encontradas {len(image_list)} referências de imagens.")
            for img_info in image_list:
                xref = img_info[0]
                if xref == 0:
                    continue
                best_bbox_tuple = None
                try:
                    rect_list = page.get_image_rects(img_info, transform=True)
                    if rect_list:
                        rect_info = rect_list[0]
                        rect_obj = None
                        if isinstance(rect_info, tuple) and len(rect_info) > 0 and isinstance(rect_info[0], fitz.Rect):
                            rect_obj = rect_info[0]
                        elif isinstance(rect_info, fitz.Rect):
                            rect_obj = rect_info
                        if rect_obj:
                            best_bbox_tuple = get_bbox_tuple(rect_obj)
                except Exception as rect_err:
                    logger.warning(f"P{page_index} - Exceção ao processar get_image_rects para xref {xref}: {rect_err}")

                page_elements.append({
                    "type": "image", "bbox": best_bbox_tuple, "xref": xref, "img_info": img_info
                })

            # --- 3. Ordenar Elementos da Página ---
            page_elements.sort(key=lambda el: (
                el["bbox"][1] if el.get("bbox") else float("inf"),
                el["bbox"][0] if el.get("bbox") else float("inf")
            ))
            logger.info(f"P{page_index} - {len(page_elements)} elementos ordenados por posição.")

            # --- 4. Processar Elementos Ordenados e Aplicar Filtros ---
            last_text_value = ""
            header_limit = page_rect.height * (HEADER_MARGIN_PERCENT / 100.0)
            footer_limit = page_rect.height * (1 - FOOTER_MARGIN_PERCENT / 100.0)
            tolerance_pixels = page_rect.width * (CENTERING_TOLERANCE_PERCENT / 100.0)

            for element in page_elements:
                if element["type"] == "text":
                    final_ordered_blocks.append({"type": "text", "value": element["value"]})
                    last_text_value = element["value"]

                elif element["type"] == "image":
                    bbox = element["bbox"]
                    xref = element["xref"]
                    processar_imagem = True

                    if not bbox:
                        processar_imagem = False
                    else:
                        img_y0 = bbox[1]; img_y1 = bbox[3]
                        if img_y0 < header_limit or img_y1 > footer_limit:
                            processar_imagem = False
                        if processar_imagem:
                            img_width = bbox[2] - bbox[0]; img_height = bbox[3] - bbox[1]
                            if img_width < MIN_IMAGE_WIDTH or img_height < MIN_IMAGE_HEIGHT:
                                processar_imagem = False
                        if processar_imagem:
                            center_x = (bbox[0] + bbox[2]) / 2; page_center_x = page_rect.width / 2
                            if not (abs(center_x - page_center_x) <= tolerance_pixels):
                                processar_imagem = False

                    if processar_imagem:
                        logger.info(f"P{page_index} - Imagem xref {xref} APROVADA nos filtros.")
                        try:
                            base_image = doc.extract_image(xref)
                            if not base_image:
                                logger.warning(f"P{page_index} - doc.extract_image(xref={xref}) retornou None ou vazio.")
                                continue

                            image_bytes = base_image["image"]
                            ext = base_image["ext"]  # Pega a extensão original

                            base64_data = base64.b64encode(image_bytes).decode("utf-8")

                            final_ordered_blocks.append({
                                "type": "image",
                                "extension": ext,
                                "base64data": base64_data,
                                "belongs_to": last_text_value,
                            })
                            logger.info(f"P{page_index} - Bloco de IMAGEM Base64 adicionado (ext: {ext}, xref {xref})")
                        except Exception as img_ex:
                            logger.error(f"P{page_index} - Erro ao extrair/codificar imagem xref {xref}: {img_ex}", exc_info=True)

            logger.info(f"Página {page_index} finalizada.")

        doc.close()
        logger.info(f"Processamento concluído para {filename}. Total de blocos: {len(final_ordered_blocks)}")

        return {
            "title": os.path.splitext(filename)[0],
            "category": "Importado",
            "tags": [],
            "blocks": final_ordered_blocks
        }
    except RuntimeError as pdf_err:
        logger.error(f"Erro [RuntimeError] ao abrir ou processar PDF {filename}: {pdf_err}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"Não foi possível processar o arquivo PDF: {pdf_err}")
    except Exception as e:
        logger.error(f"Erro geral inesperado [Exception] ao processar {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erro interno no servidor ao processar PDF: {e}")

# --- Endpoint da API ---
@app.post("/upload-pdf", summary="Processa PDF e retorna texto e imagens Base64 (v7)")
async def upload_pdf(file: UploadFile = File(..., description="Arquivo PDF a ser processado.")):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Tipo de arquivo não suportado.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail=f"Arquivo PDF excede {MAX_PDF_SIZE_MB}MB.")
    logger.info(f"Recebendo arquivo: {file.filename} ({file.content_type})")
    try:
        return await asyncio.to_thread(process_pdf, pdf_bytes, file.filename)
    finally:
        await file.close()

# --- Execução ---  teste
# uvicorn main:app --reload --port 8001
