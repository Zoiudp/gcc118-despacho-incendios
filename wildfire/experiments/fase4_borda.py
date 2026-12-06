# -*- coding: utf-8 -*-
"""O recorte da instância trunca o incêndio? Medida nas 16 instâncias da Fase 3.

O PROBLEMA
    Em `fase4_incerteza` e `fase4_oat`, com vento de 60 ou 120 graus nem a
    busca local com informação perfeita ataca. A suspeita, medida em
    01/12/2026 com um rascunho: o fogo atravessa o recorte de +-0,15 graus em
    cerca de 1 h, e o que se conta como queimado é o fogo DENTRO da janela.
A REGRA
    Para cada instância e direção de vento (90 e 60 graus, 12 m/s), conta as
    células que queimam até T sem despacho, quantas delas estão na borda do
    recorte (menos de 6 vizinhas na rede do fogo) e a primeira chegada do fogo
    a uma célula de borda.
O QUE NÃO É
    Não diz quanto o incêndio queimaria fora da janela: essa área não existe
    na instância.

USO
    python -m wildfire.experiments.fase4_borda
"""
from __future__ import annotations

import csv
import os
from collections import Counter

from wildfire.core import ea_model as EA
from wildfire.experiments.bancada import carrega_app
from wildfire.experiments.fase4_incerteza import _monta_cenario
from wildfire.experiments.run_gr import HORIZONTE, RESOLUCAO
from wildfire.paths import RL_DATA

SAIDA = RL_DATA / "fase4_borda.csv"


def main() -> int:
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    with open(RL_DATA / "fase3_instancias.csv", encoding="utf-8") as f:
        focos = [int(r["foco"]) for r in csv.DictReader(f)]
    tmp = SAIDA.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["foco", "vento_de", "celulas", "borda",
                                          "queimam", "queimam_borda",
                                          "t_borda_min", "t_ultima_min"])
        w.writeheader()
        for direc in (90.0, 60.0):
            for g in focos:
                inst, _ = _monta_cenario(app, g, dict(vento_ms=12.0, vento_de=direc,
                                                      atraso_min=0.0))
                grau = Counter(i for i, _j, _t in inst["fire_arcs"])
                n = inst["n_nodes"]
                borda = {i for i in range(n) if grau[i] < 6}
                b0 = EA.free_arrival(inst)
                q = [i for i in range(n) if b0[i] <= HORIZONTE]
                qb = [i for i in q if i in borda]
                w.writerow(dict(foco=g, vento_de=direc, celulas=n, borda=len(borda),
                                queimam=len(q), queimam_borda=len(qb),
                                t_borda_min=round(min(b0[i] for i in qb), 1) if qb else "",
                                t_ultima_min=round(max(b0[i] for i in q), 1)))
    os.replace(tmp, SAIDA)
    print("-> %s" % SAIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
