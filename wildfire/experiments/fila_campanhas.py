# -*- coding: utf-8 -*-
"""Fila de campanhas: uma de cada vez, com a máquina livre, à prova de queda.

O PROBLEMA
    As campanhas usam orçamento de RELÓGIO (20 s por método): duas ao mesmo
    tempo roubam busca uma da outra. Medido em 30/11/2026: com a C1 do GRASP
    rodando, o pré-voo de um segundo processo deu a gulosa 1,70x mais lenta
    que na C1, mesmo com 16 núcleos, e a trava recusou. Além disso, uma
    campanha presa à sessão do editor morre quando a sessão fecha (caiu às
    00:57 de 30/11, em 51 de 150).
A REGRA
    1. Espera o processo indicado (--espera-pid) terminar.
    2. Para cada etapa, na ordem: se o arquivo FINAL já existe, pula; se há
       .parcial.csv, retoma (--retoma); senão, roda do zero.
    3. Entre etapas, se existir data/rl_data/PARAR_FILA, para.
    4. Cada etapa grava no seu próprio log; a fila grava início, fim e código
       de saída em data/rl_data/_fila.log. Código diferente de zero não
       interrompe a fila: as etapas são independentes, e a etapa falha pode
       ser retomada depois.
O QUE NÃO É
    Não decide nada sobre os resultados. Conferir cada campanha (processo,
    data do arquivo, contagem) continua sendo trabalho de quem lê o log.

USO
    python -m wildfire.experiments.fila_campanhas --espera-pid 1234 [--ensaio]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from wildfire.paths import RL_DATA

RAIZ = Path(__file__).resolve().parents[2]
PARAR = RL_DATA / "PARAR_FILA"
LOG = RL_DATA / "_fila.log"

# (nome, módulo e argumentos, arquivo final, log da etapa, aceita --retoma)
ETAPAS = [
    ("A1 GRASP calibrado",
     ["wildfire.experiments.calibra_smac", "c1", "--metodo", "grasp"],
     RL_DATA / "c1_grasp_calibrado.csv", RL_DATA / "_c1_grasp_calibrado.log", True),
    ("B6 figura dos cinco planos",
     ["wildfire.experiments.compare_visual", "--foco", "31267", "--budget", "20",
      "--lang", "en"],
     None, RL_DATA / "_figuras.log", False),
    ("A2 PRH fiel",
     ["wildfire.experiments.run_prh_psp"],
     RL_DATA / "c1_prh_psp.csv", RL_DATA / "_c1_prh_psp.log", True),
    ("A3 regimes de vento",
     ["wildfire.experiments.run_vento", "--n-inst", "50"],
     RL_DATA / "c1_vento.csv", RL_DATA / "_c1_vento.log", True),
]


def anota(msg: str) -> None:
    linha = "%s  %s" % (datetime.now().isoformat(timespec="seconds"), msg)
    print(linha, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def vivo(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def comando(mod_args: list[str], final: Path | None, retoma: bool) -> list[str] | None:
    """None = pular (arquivo final já existe)."""
    if final is not None and final.exists():
        return None
    cmd = [sys.executable, "-u", "-m"] + mod_args
    if retoma and final is not None and final.with_suffix(".parcial.csv").exists():
        cmd.append("--retoma")
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--espera-pid", type=int, default=None)
    ap.add_argument("--ensaio", action="store_true",
                    help="só mostra o que faria, sem esperar nem rodar")
    ap.add_argument("--etapas", nargs="*", default=None,
                    help="só as etapas cujo nome começa por estes prefixos "
                         "(ex.: --etapas A2). Padrão: todas. Existe para refazer "
                         "uma etapa sem repetir as outras (A2 em 30/11/2026).")
    a = ap.parse_args()
    if a.etapas:
        global ETAPAS
        ETAPAS = [e for e in ETAPAS if any(e[0].startswith(p) for p in a.etapas)]
        if not ETAPAS:
            print("nenhuma etapa com os prefixos", a.etapas)
            return 2

    if a.ensaio:
        for nome, mod_args, final, log, ret in ETAPAS:
            cmd = comando(mod_args, final, ret)
            print("%-28s %s" % (nome, "PULA (final existe)" if cmd is None
                                else " ".join(cmd[3:]) + "  >> " + log.name))
        return 0

    anota("fila iniciada (pid %d); esperando pid %s" % (os.getpid(), a.espera_pid))
    while a.espera_pid and vivo(a.espera_pid):
        time.sleep(60)
    anota("pid %s terminou" % a.espera_pid)

    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
    for nome, mod_args, final, log, ret in ETAPAS:
        if PARAR.exists():
            anota("PARAR_FILA encontrado; fila interrompida antes de: " + nome)
            return 0
        cmd = comando(mod_args, final, ret)
        if cmd is None:
            anota("%s: pulada, %s já existe" % (nome, final.name))
            continue
        anota("%s: inicio -> %s" % (nome, " ".join(cmd[3:])))
        with open(log, "a", encoding="utf-8") as f:
            f.write("=== fila: %s em %s ===\n"
                    % (nome, datetime.now().isoformat(timespec="seconds")))
            f.flush()
            r = subprocess.run(cmd, cwd=RAIZ, env=env, stdout=f, stderr=subprocess.STDOUT)
        anota("%s: fim, codigo %d" % (nome, r.returncode))
    anota("fila concluida")
    return 0


if __name__ == "__main__":
    sys.exit(main())
