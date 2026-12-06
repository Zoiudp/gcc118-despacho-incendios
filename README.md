# Despacho de guarnições no ataque estendido a incêndios florestais

Código, resultados e relatório do trabalho prático de **GCC118 – Programação
Matemática** (UFLA, semestre 2026/2). Autor: Rodrigo Marques Duarte. Docentes:
Mayron César O. Moreira e Andreza C. Beezão Moreira.

Quando um incêndio florestal é detectado, a central decide quais guarnições
despachar, por quais estradas e em quais pontos atacar o fogo. Cada guarnição
pode atacar vários pontos em sequência. O trabalho modela esse problema com
dados públicos de Minas Gerais, segundo o modelo de ataque estendido de
Alvelos, Marto e Mendes (2026), chamado aqui de [EA]. Um modelo exato
(programação inteira mista, resolvido pelo SCIP) é comparado com uma
construtiva, uma busca local e três meta-heurísticas: GRASP, ALNS e busca em
feixe.

## Conteúdo

| Caminho | Conteúdo |
|---|---|
| `wildfire/core/` | Simulador da paisagem de MG e avaliador de planos de [EA] (`ea_model.py`) |
| `wildfire/optimize/mip_ea.py` | Modelo exato |
| `wildfire/heuristics/ea/` | Construtiva, busca local e meta-heurísticas. As restrições de [EA] ficam em `solution.py` |
| `wildfire/experiments/` | Campanhas das Fases 2 a 4 e geração de números, tabelas e figuras do relatório |
| `wildfire/geoprep/` | Recorte e instalação das bases geográficas de MG |
| `tests/` | Testes automatizados (pytest) |
| `TrabalhoPL/` | Entregas das Fases 0, 2 e 3 e o relatório final em LaTeX (`relatorio_final/`) |
| `data/rl_data/` | Resultados das campanhas, lidos pelo relatório |
| `data/README.md` | Fontes e atribuição das bases geográficas |
| `docs/CATALOGO_PARAMETROS.md` | Parâmetros do modelo e onde cada um é definido |

Todo método devolve um plano, e o mesmo avaliador
(`wildfire.core.ea_model.evaluate`) calcula o valor de todos. Nenhum método
pontua o próprio plano.

## Instalação

Requer Python 3.12. Os passos abaixo foram executados num clone limpo, com um
ambiente virtual novo, em Windows 11. Linux e macOS não foram testados. Em
Linux, instale também o pacote de sistema `python3-tk`, porque o simulador
importa `tkinter`.

```bash
git clone https://github.com/Zoiudp/gcc118-despacho-incendios.git
cd gcc118-despacho-incendios
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m wildfire.geoprep.baixa_bases_mg
```

O último comando baixa o pacote de bases de MG (243 MB) da Release
`bases-mg-v1`. Ele confere o SHA-256 antes de instalar e recusa sobrescrever
qualquer arquivo diferente que já esteja em `data/`. Rode todos os comandos a
partir da raiz do repositório, com `python -m`.

## Reprodução, do mais barato ao mais caro

### 1. Testes

```bash
python -m pytest tests/ -q
```

Num clone limpo, com o ambiente recém-instalado, 310 testes passaram em 2 min
7 s. A primeira execução monta a grade de MG a partir das bases (cerca de
1 min) e grava um cache de 380 MB em `data/cache/`. As execuções seguintes leem
esse cache.

### 2. Números, tabelas e figuras do relatório

```bash
python -m wildfire.experiments.fig_fase4
```

O script lê os CSVs de `data/rl_data/` e regrava, em
`TrabalhoPL/relatorio_final/`, os arquivos `numeros.tex`, `tab_escada.tex`,
`tab_instancias.tex` e três figuras de `figs/`. O relatório lê esses arquivos
por `\input` e `\includegraphics`. Num clone limpo, o script rodou em 4 s e
regravou todos idênticos byte a byte, e `git status` não acusou mudança.

A figura `figs/redes_mecanismo.png` vem de outro script, que resolve uma
instância e levou 43 s no clone limpo:

```bash
python -m wildfire.experiments.fig_rede_ea --out TrabalhoPL/relatorio_final/figs/redes_mecanismo.png
```

Ela também saiu idêntica byte a byte.

### 3. Campanhas

Cada campanha regrava o seu CSV em `data/rl_data/`. Depois de rodar, `git diff`
mostra o que mudou em relação ao resultado publicado. Todos os comandos
começam por `python -m wildfire.experiments.`.

| Fase | Comando | Grava em `data/rl_data/` |
|---|---|---|
| 2 | `run_mip_escada` | `mip_escada.csv` |
| 2 | `run_mip_cenarios` | `mip_cenarios.csv` |
| 3 | `run_fase3` | `fase3.csv` |
| 3 | `fase3_extras` | `fase3_bl200.csv` |
| 3 | `fase3_exato_reparo` | `fase3_exato_reparo.csv` e `mip_escada_reparada.csv` |
| 3 | `fase3_instancias` | `fase3_instancias.csv` |
| 3 | `calibra_smac prepara`, depois `calibra_smac calibra --metodo grasp` (e `alns`, `feixe`) | `smac/` |
| 3 | `calibra_smac c1 --metodo grasp` | `c1_grasp_calibrado.csv` |
| 4 | `fase4_exato_fiel` | `fase4_exato_fiel.csv` |
| 4 | `fase4_exato_tempo` | `fase4_exato_tempo.csv` |
| 4 | `fase4_incerteza`, depois `fase4_analise` | `fase4_incerteza.csv`, `fase4_resumo.csv` e `fase4_resumo.json` |
| 4 | `fase4_borda` | `fase4_borda.csv` |
| 4 | `fase4_oat` | `fase4_oat.csv` |

A calibração pede os pacotes de `requirements-opcional.txt`. Ela usa como
corpus as 150 instâncias de `c1_metodos.csv`, resultado de uma campanha maior
do mestrado que inclui as instâncias deste trabalho.

Três avisos para quem comparar resultados:

- **O exato** deve reproduzir o valor ótimo sempre que o SCIP provar
  otimalidade dentro do limite de tempo. No clone limpo, `fase4_exato_fiel`
  reproduziu os 8 ótimos e os 64 planos do CSV publicado. Só mudaram a hora e
  o tempo de execução.
- **As meta-heurísticas** param por relógio. Em outra máquina, elas fazem outro
  número de iterações e podem chegar a outro valor. A calibração mede a
  velocidade da máquina antes de começar. Se ela estiver mais de 1,25 vez mais
  lenta que a da campanha original, a calibração recusa rodar, salvo com
  `--forca`.
- **A coluna `commit`** dos CSVs aponta para o repositório de trabalho do
  autor, onde as campanhas rodaram antes desta publicação. O valor
  `97694d3+sujo` indica código com alterações ainda não registradas, e esse
  commit não existe aqui. O que liga este código aos CSVs é a verificação da
  seção seguinte.

## O que foi verificado antes da publicação

Tudo abaixo foi executado num clone limpo deste repositório, com um ambiente
virtual novo que só tinha `requirements.txt`, em Windows 11.

- **Recorte das bases.** Em cada uma das oito camadas recortadas, a leitura do
  recorte é idêntica à da base nacional: mesmas feições, mesma geometria em
  WKB, mesmos atributos.
- **Grade de MG.** Montada a partir do recorte, a grade tem as 35 estruturas
  que o cache guarda com o mesmo SHA-256 da grade montada a partir das bases
  nacionais. Como controle, retirar uma única feição de vegetação muda 3
  dessas 35 digitais.
- **Testes.** Os 310 testes passam.
- **Relatório.** `fig_fase4` e `fig_rede_ea` regravam números, tabelas e
  figuras idênticos byte a byte.
- **Instâncias.** `fase3_instancias` remonta as 16 instâncias da Fase 3 e
  confere, contra `fase3.csv`, o número de candidatas e o Z1 sem despacho de
  cada uma. O CSV regravado saiu idêntico.
- **Exato.** `fase4_exato_fiel` reproduz os 8 ótimos e os 64 planos.

As demais campanhas (`run_fase3`, `fase4_incerteza`, `fase4_oat`, a calibração
e as outras da tabela) não foram executadas de novo antes da publicação.

## Numeração das restrições

Os comentários do código e as entregas das Fases 2 e 3 usam uma numeração de
restrições diferente da do capítulo de [EA]. O relatório final usa a do
capítulo. Esta tabela converte uma na outra.

| O que a restrição faz | Numeração do código | Capítulo de [EA] |
|---|---|---|
| propagação do fogo (dual do caminho mínimo) | (1)–(5) | (1)–(5) |
| conservação de fluxo da rota | (6)–(8) | (6)–(8) |
| nó atacado pertence à rota | (9) | (9) |
| teto `g^r` de ataques | — | (10) |
| domínio das variáveis | (11) | (11) |
| preparação `n^r` | (7) | (12) |
| chegada e partida através do arco | (8) | (13) |
| partida ≥ chegada no nó visitado | — | (14) |
| duração da rota ≤ `h^r` | — | (15) |
| atraso do fogo `t^fr` | (12) | (16) |
| segurança | (14) | (17) |
| limite `UB^{fr}` | — | (18) |
| duração do ataque `d^r` | (10) | (19) |
| ataque direto: chegar antes do fogo | (15) | (20) |
| ataque direto: ficar até `t^f + d^r` | (16) | (21) |
| ataque indireto: concluir a obra antes do fogo | (17) | (22) |
| ataque indireto: retirar-se antes do fogo | (18) | (23) |
| objetivos `Z1` a `Z4` | — | (24)–(26) |

A colisão que mais confunde é a (16). No código, (16) é a permanência do ataque
direto, que no capítulo é a (21). A (16) do capítulo é o atraso do fogo.

Alguns comentários citam documentos de planejamento do mestrado
(`docs/PLANO_*.md`) que não fazem parte deste repositório.

## Ambiente em que os resultados foram gerados

Notebook Dell G15 5515, AMD Ryzen 7 5800H (8 núcleos, 3,2 GHz), 16 GB de
memória, Windows 11 Home 64 bits. Python 3.12.6, NumPy 2.0.2, SciPy 1.13.1,
SCIP 10.0.2 pela interface PySCIPOpt 6.2.1 e SMAC3 2.4.1. As versões de todos os
pacotes estão fixadas em `requirements.txt` e `requirements-opcional.txt`.

## Referência do modelo

Alvelos, F.; Marto, M.; Bergsten Mendes, A. A MIP model for wildfire extended
attack. In: Alvelos, F.; Martins, I.; Rocha, A. M. A. C. (eds.), *Advances in
Optimization and Wildfire*. Lecture Notes in Operations Research. Springer,
2026, p. 73–86. DOI:
[10.1007/978-3-032-03108-2_5](https://doi.org/10.1007/978-3-032-03108-2_5).

## Uso de inteligência artificial

A declaração de uso de inteligência artificial está ao fim do relatório final
(`TrabalhoPL/relatorio_final/main.tex`).

## Licença

- **Código** (`wildfire/`, `tests/` e os scripts `.py` de `TrabalhoPL/`):
  licença MIT, no arquivo `LICENSE`.
- **Textos, figuras e resultados** (relatório, entregas das fases, `figures/` e
  `data/rl_data/`): licença Creative Commons Atribuição 4.0 Internacional
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt_BR)).
- **Bases geográficas** do pacote da Release: valem as regras de cada fonte,
  descritas em `data/README.md`.
