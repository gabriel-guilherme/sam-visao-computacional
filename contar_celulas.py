"""Conta células em uma imagem usando o SAM (Segment Anything Model).

Uso:  python contar_celulas.py caminho/da/imagem.tif
"""
import os
import sys
from pathlib import Path

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # silencia avisos de metadados TIFF
import cv2
import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

PASTA = Path(__file__).parent
PESOS = PASTA / "modelos" / "sam_vit_b_01ec64.pth"

AREA_MIN, AREA_MAX = 40, 4000
CONTRASTE_MIN = 8
SOBREPOSICAO_MAX = 0.5


def carregar_imagem(caminho):
    """Lê a imagem (8 ou 16 bits) e devolve RGB de 8 bits com contraste ajustado."""
    img = cv2.imread(str(caminho), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(caminho)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    baixo, alto = np.percentile(img, (1, 99.8))
    img = np.clip((img - baixo) / max(alto - baixo, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def criar_gerador():
    """Carrega o SAM no modo automático (grade de pontos como prompt)."""
    sam = sam_model_registry["vit_b"](checkpoint=str(PESOS))
    sam.to("cuda" if torch.cuda.is_available() else "cpu")
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=32,     
        pred_iou_thresh=0.80,       
        stability_score_thresh=0.85, 
        crop_n_layers=1, 
        crop_n_points_downscale_factor=2,
    )


def filtrar(mascaras, img):
    """Mantém só o que parece célula e devolve um mapa de rótulos (0 = fundo)."""
    cinza = img[..., 0]
    fundo = np.median(cinza)
    rotulos = np.zeros(cinza.shape, dtype=np.int32)
    n = 0
    for m in sorted(mascaras, key=lambda m: m["area"]):
        seg = m["segmentation"]
        if not AREA_MIN <= m["area"] <= AREA_MAX:
            continue
        if cinza[seg].mean() - fundo < CONTRASTE_MIN:
            continue
        if (rotulos[seg] > 0).mean() > SOBREPOSICAO_MAX:
            continue
        n += 1
        rotulos[seg & (rotulos == 0)] = n
    return rotulos


def contar(img, gerador):
    """Devolve (quantidade de células, mapa de rótulos, total de máscaras brutas)."""
    mascaras = gerador.generate(img)
    rotulos = filtrar(mascaras, img)
    return int(rotulos.max()), rotulos, len(mascaras)


def desenhar(img, rotulos):
    """Pinta cada célula com uma cor e desenha o contorno."""
    saida = img.copy()
    rng = np.random.default_rng(3)
    for i in range(1, rotulos.max() + 1):
        m = rotulos == i
        hsv = np.uint8([[[rng.integers(0, 180), 170, 255]]])
        cor = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        saida[m] = (0.55 * saida[m] + 0.45 * cor).astype(np.uint8)
        bordas, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(saida, bordas, -1, cor.tolist(), 1)
    return saida


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    entrada = Path(sys.argv[1])
    imagem = carregar_imagem(entrada)
    total, rotulos, brutas = contar(imagem, criar_gerador())
    destino = PASTA / "resultados" / f"{entrada.stem}_contagem.png"
    destino.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(destino), cv2.cvtColor(desenhar(imagem, rotulos), cv2.COLOR_RGB2BGR))
    print(f"Máscaras geradas pelo SAM: {brutas}")
    print(f"Células contadas:          {total}")
    print(f"Imagem salva em:           {destino}")
