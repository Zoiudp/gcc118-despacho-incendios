# -*- coding: utf-8 -*-
"""Equações da apresentação como PNG (mathtext, fonte STIX), na notação do
relatório final (TrabalhoPL/relatorio_final/main.tex, Seção 3.1).

Os slides não têm subscrito em texto e não carregam fontes dentro de SVG, por
isso cada restrição vira imagem. Gera em assets/eq_*.png e assets/modelo.png e
imprime o tamanho de cada uma (exibir com metade dos pixels).

USO
    python TrabalhoPL/apresentacao/gera_equacoes.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

DEST = Path(__file__).resolve().parent / "assets"
INK = "#1B2330"
CORES = {"obj": INK, "fogo": "#A8431F", "tempo": "#2F6EA5", "janela": "#2A7F76",
         "seg": "#6B4E9B"}
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})

EQS = {
    "obj": r"$\min\ \sum_{i:\,b_i \leq T} w_i\, y_i$",
    "fogo_sup": r"$t_j \leq t_i + \tau_{ij} + D_i, \qquad D_i = t^{fr}\!\!\sum_{(u,p):\ i \in F_p}\! x_{up}$",
    "fogo_inf": r"$t_j \geq t_i + \tau_{ij} + D_i - M\,(1 - s_{ij}), \qquad \sum_i s_{ij} + s^L_j = 1$",
    "mtt": r"$t_j = \min_{i}\ \left( t_i + \tau_{ij} \right), \qquad \tau_{ij} = d_{ij}\,/\,R_{ij}$",
    "queima": r"$t_i \geq b_i + (T + \varepsilon - b_i)\,(1 - y_i)$",
    "teto": r"$\sum_p x_{up} \leq g^r$",
    "preparo": r"$a_{up} \geq n_u + c^0_{up}\quad$ (primeiro ataque)",
    "duracao": r"$e_{up} \geq a_{up} + d_u$",
    "encad": r"$a_{uq} \geq e_{up} + c_{pq}\quad$ ($q$ depois de $p$)",
    "horizonte": r"$a_{up} \leq T$",
    "direto": r"$a_{up} \leq t_i \quad e \quad e_{up} \geq t_i + d_u \qquad \forall\, i \in F_p$",
    "indireto": r"$a_{up} + d_u \leq t_i \quad e \quad e_{up} \leq t_i \qquad \forall\, i \in F_p$",
    "seg": r"$e_{up} + \delta \leq t_i \qquad \forall\,(\delta, i) \in E_{pq}$",
    "seg0": r"$n_u + \delta \leq t_i \qquad \forall\,(\delta, i) \in E^0_{up}$",
}
# cor de cada equação isolada
GRUPO = {"obj": "obj", "fogo_sup": "fogo", "fogo_inf": "fogo", "mtt": "fogo",
         "queima": "fogo", "teto": "tempo", "preparo": "tempo", "duracao": "tempo",
         "encad": "tempo", "horizonte": "tempo", "direto": "janela",
         "indireto": "janela", "seg": "seg", "seg0": "seg"}

# o modelo completo, na forma com big-M do relatório (restrições 1 a 14)
MODELO = [
    ("obj", "objetivo", r"(1)  $\min\ \sum_{i:\,b_i\leq T} w_i\,y_i$"),
    ("fogo", "fogo: caminho mínimo\ncom atraso  [EA (1)-(5), (16)]",
     r"(2)  $t_j \leq t_i + \tau_{ij} + D_i,\qquad t_j \geq t_i + \tau_{ij} + D_i - M_{ij}(1-s_{ij})$"),
    ("fogo", "", r"(3)  $t_j \geq L - (L-b_j)(1-s^L_j),\qquad \sum_i s_{ij} + s^L_j = 1$"),
    ("fogo", "queima", r"(4)  $t_i \geq b_i + (T+\varepsilon-b_i)(1-y_i)$"),
    ("tempo", "relógio da guarnição\n[EA (10), (12), (13), (19)]",
     r"(5)  $\sum_p x_{up} \leq g^r,\qquad a_{up} \leq T + M(1-x_{up})$"),
    ("tempo", "", r"(6)  $a_{up} \geq n_u + c^0_{up} - M\pi_{up} - M(1-x_{up}),\qquad e_{up} \geq a_{up} + d_u - M(1-x_{up})$"),
    ("janela", "janelas de ataque\n[EA (20)-(23)]",
     r"(7)  direto:  $a_{up} \leq \hat t_i + T(1-x_{up}),\qquad e_{up} \geq \hat t_i + d_u - T(1-x_{up})$"),
    ("janela", "", r"(8)  indireto:  $a_{up} + d_u \leq \hat t_i + T(1-x_{up}),\qquad e_{up} \leq \hat t_i + T(1-x_{up})$"),
    ("tempo", "ordem e encadeamento",
     r"(9)  $o_{upq} \leq x_{up},\ \ o_{upq} \leq x_{uq},\ \ o_{upq} + o_{uqp} \geq x_{up} + x_{uq} - 1$"),
    ("tempo", "", r"(10)  $a_{uq} \geq e_{up} + c_{pq} - M(1-o_{upq})$"),
    ("seg", "segurança  [EA (17)]",
     r"(11)  $e_{up} + \delta \leq t_i + (g^r{+}1)M(1-o_{upq}) + M(\pi_{uq} - \pi_{up} - 1)$"),
    ("seg", "", r"(12)  $n_u + \delta \leq t_i + M\pi_{up} + M(1-x_{up})$"),
]


def salva(fig, nome):
    p = DEST / nome
    fig.savefig(p, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    w, h = Image.open(p).size
    print("%-18s %4d x %3d  (exibir %d x %d)" % (nome, w, h, w // 2, h // 2))


def main():
    DEST.mkdir(exist_ok=True)
    for nome, tex in EQS.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=26, color=CORES[GRUPO[nome]])
        salva(fig, "eq_%s.png" % nome)
    fig = plt.figure(figsize=(16.4, 0.62 * len(MODELO) + 0.2))
    n = len(MODELO)
    for k, (g, rot, tex) in enumerate(MODELO):
        y = 1 - (k + 0.6) / n
        if rot:
            fig.text(0.005, y, rot, fontsize=17, color=CORES[g], va="center",
                     family="Segoe UI", weight="bold")
        fig.text(0.25, y, tex, fontsize=21, color=CORES[g] if g != "obj" else INK,
                 va="center")
    salva(fig, "modelo.png")


if __name__ == "__main__":
    main()
