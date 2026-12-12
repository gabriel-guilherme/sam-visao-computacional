# Contagem de células com SAM

Conta núcleos celulares em uma imagem de microscopia usando o Segment Anything Model (ViT-B), sem treinamento.

## Rodar

No PowerShell, dentro desta pasta:

```powershell
.\.venv\Scripts\python contar_celulas.py dados\images\IXMtest_A09_s1_w1CE70AD49-290D-4312-82E6-CDC717F32637.tif
```

O total aparece no terminal e a imagem colorida fica em `resultados\`.

## Instalar em outro computador

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### Baixar o modelo

Os pesos do SAM (375 MB) não estão no repositório, porque passam do limite de 100 MB do GitHub. Baixe e coloque em `modelos\`:

```powershell
New-Item -ItemType Directory -Force modelos
Invoke-WebRequest https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -OutFile modelos\sam_vit_b_01ec64.pth
```

Ou baixe pelo navegador: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

## Arquivos

| Arquivo | O que é |
|---|---|
| `contar_celulas.py` | Segmenta e conta as células de uma imagem |
| `dados\images\` | Imagem de exemplo (conjunto BBBC039) |
| `modelos\` | Pesos do SAM ViT-B (baixar à parte, veja acima) |
| `resultados\` | Imagem com as células contadas |

## Referências

- Kirillov et al., *Segment Anything*, ICCV 2023.
- Conjunto BBBC039v1, Broad Bioimage Benchmark Collection; Ljosa et al., *Nature Methods*, 2012.
