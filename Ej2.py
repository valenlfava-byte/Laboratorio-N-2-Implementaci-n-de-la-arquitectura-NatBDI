# %% Celda 1 - Política de contingencia con contador + funciones de reporte
class CountingRandomPolicy(FallbackPolicy):
    """Igual que RandomPolicy, pero registra cada activación (y usa el estado actual)."""

    def __init__(self):
        self.log = []  

    @property
    def activations(self) -> int:
        return len(self.log)

    def fallback_action(self, current_state: State) -> str:
        ubicacion = next((b for b in current_state.beliefs if b.startswith("you are in")), "?")
        acciones = current_state.available_actions
        accion = random.choice(acciones) if len(acciones) > 0 else ""
        self.log.append((ubicacion, accion))
        return accion


def reportar(belief_base, policy):
    estados = belief_base.memory
    final = belief_base.get_current_beliefs()
    puntaje = sum(s.reward for s in estados)
    print(f"Tarea terminada (completed): {final.completed}")
    print(f"Puntaje final (suma de recompensas): {puntaje}")
    print(f"Acciones ejecutadas en el entorno: {len(estados) - 1}")
    print(f"Activaciones de la política de contingencia: {policy.activations}")
    for ubicacion, accion in policy.log:
        print(f"   - {ubicacion}: {accion!r}")


def imprimir_trazas(belief_base, intention_trace):
    print("=== TRAZA DE INTENCIONES ===")
    for i, it in enumerate(intention_trace):
        print(f"{i:02d}  {it.intention_type.name:<7} {it.description}")
    print("\n=== TRAZA DE CREENCIAS (un estado por acción) ===")
    for t, s in enumerate(belief_base.memory):
        ubic = next((b for b in s.beliefs if b.startswith("you are in")), "?")
        print(f"t={t:02d}  recompensa={s.reward}  {ubic}")
        print(f"       último hecho: {s.beliefs[-1][:110]}")


# %% Celda 2 - Cargar la variación, explorarla y construir la librería de planes
TAREA = "find-non-living-thing"
VARIACION = 0


def cargar_entorno():
    e = ScienceWorldEnv()
    e.load(TAREA, VARIACION, generateGoldPath=True)
    return e


env = cargar_entorno()
print("Tarea:", env.get_task_description())
objetivo_principal = parse_task_description(env)
print("Objetivo que usa el agente:", repr(objetivo_principal))

# Secuencia de acciones de referencia que provee ScienceWorld 
gold = env.get_gold_action_sequence()
print("Secuencia de referencia:", gold)

sala_inicial = re.search(r"called the ([\w ]+?)\.", env.look()).group(1)

# Se parte la secuencia en tres tramos: buscar el objeto, tomarlo, entregarlo
i_focus = next(i for i, a in enumerate(gold) if a.startswith("focus on"))
i_pick = next((i for i, a in enumerate(gold) if i > i_focus and a.startswith("pick up")), i_focus)

tramo_busqueda = gold[:i_focus]
tramo_toma = gold[i_focus:i_pick + 1]
tramo_entrega = gold[i_pick + 1:]

sala_objeto = sala_inicial
for a in tramo_busqueda:
    if a.startswith("go to "):
        sala_objeto = a[len("go to "):]

print("Sala inicial:", sala_inicial, "| sala del objeto:", sala_objeto)
print("Búsqueda:", tramo_busqueda)
print("Toma:", tramo_toma)
print("Entrega:", tramo_entrega)


def construir_libreria(contexto_entrega: list = None) -> PlanLibrary:
    lib = PlanLibrary()

    # Plan raíz: sin contexto (siempre aplicable). Su cuerpo es una submeta.
    lib.add_plan(Plan(goal=objetivo_principal, context=[],
                      body=["reach the non-living thing"]))

    # Buscar: acciones de navegación y, al final, la submeta siguiente.
    lib.add_plan(Plan(goal="reach the non-living thing",
                      context=[f"you are in the {sala_inicial}"],
                      body=tramo_busqueda + ["take the non-living thing"]))

    # Tomar: focus on + pick up y, al final, la submeta de entrega.
    lib.add_plan(Plan(goal="take the non-living thing",
                      context=[f"you are in the {sala_objeto}"],
                      body=tramo_toma + ["deliver the non-living thing"]))

    # Entregar: ir hasta la caja y mover el objeto.
    ctx_entrega = contexto_entrega if contexto_entrega is not None else [f"you are in the {sala_objeto}"]
    lib.add_plan(Plan(goal="deliver the non-living thing", context=ctx_entrega, body=tramo_entrega))
    return lib


# %% Celda 3 - Ejecución con la librería completa
random.seed(0)
env = cargar_entorno()
politica = CountingRandomPolicy()
creencias, intenciones = reasoning_cycle(env, construir_libreria(), nli_model, politica)
reportar(creencias, politica)


# %% Celda 4 - Trazas de la ejecución completa (para el análisis)
imprimir_trazas(creencias, intenciones)


# %% Celda 5 - Experimento: el plan de entrega existe, pero su contexto no se cumple
otra_sala = next(s for s in ["bedroom", "bathroom", "workshop"] if s != sala_objeto)

random.seed(0)
env = cargar_entorno()
politica_inc = CountingRandomPolicy()
creencias_inc, intenciones_inc = reasoning_cycle(
    env, construir_libreria(contexto_entrega=[f"you are in the {otra_sala}"]), nli_model, politica_inc)
reportar(creencias_inc, politica_inc)
imprimir_trazas(creencias_inc, intenciones_inc)

#Reporte si el agente pudo completar la tarea y el puntaje final obtenido (que se calcula sumando las recompensas
#individuales por cada estado). Asimismo, indique la cantidad de veces que se ejecutó una
#acción de la política de contingencia. Por último, analice las trazas de creencias y de
#intenciones devueltas.

## Ejercicio 3: Resultados y análisis

### Ejecución con la librería completa

#- **¿Completó la tarea?** Sí (`completed = True`).
#- **Puntaje final:** 100 (8 + 17 + 0 + 50 + 25, más el 0 del estado inicial).
#- **Activaciones de la política de contingencia:** 0.
#- **Acciones ejecutadas en el entorno:** 5, que coinciden con la secuencia de referencia de ScienceWorld.

### Análisis de la traza de intenciones

#La traza tiene 9 intenciones: 4 submetas y 5 acciones. Comienza con la submeta principal `find a(n) non-living thing`, 
#cuyo plan (sin contexto) se expande en `reach the non-living thing`. Esta se reemplaza por las acciones de navegación
#(`open door to kitchen`, `go to kitchen`, `look around`) y por la submeta `take the non-living thing`, que a su vez se expande 
#en `focus on table` y en la submeta `deliver the non-living thing`, que termina en `move table to red box`.

#Cada submeta aparece una sola vez y se reemplaza por los pasos de su plan. Las submetas están siempre al final del cuerpo, 
#por lo que la cola respeta el orden de ejecución. No aparece ninguna acción de la política de contingencia.

### Análisis de la traza de creencias

#Hay 6 estados: el inicial (t=0) y uno por cada acción. La ubicación pasa de `hallway` a `kitchen` en t=2, tras `go to kitchen`. 
#La recompensa aparece de forma incremental: 8 al abrir la puerta, 17 al entrar a la cocina, 0 en `look around`, 50 al hacer `focus
#on table` y 25 al mover la mesa a la caja roja. La suma es 100 y en el último estado `completed = True`.

#Cada plan se aplicó porque el NLI consideró implicado su contexto (`you are in the hallway`, `you are in the kitchen`) a partir de
#las creencias del agente en ese momento.

### Experimento: contexto de entrega no satisfecho

#Se cambió el contexto del plan `deliver the non-living thing` a una sala distinta de la cocina (`bedroom`). Al procesar esa submeta, 
#el NLI no consideró implicado el contexto (el agente estaba en la cocina), por lo que `get_candidate_plans` devolvió una lista vacía y
#se activó la política de contingencia **1 vez**. Eligió al azar la acción `connect sodium chloride to drawer in cupboard`, que es 
#inválida ("No known action matches that input").

#Como el fallback agrega una sola acción y no vuelve a encolar la submeta, la cola quedó vacía y el ciclo terminó. Resultado: tarea **no 
#completada** (`completed = False`) y puntaje **75**, sin la recompensa de 25 por la entrega.

#Esto muestra que la política de contingencia solo se activa cuando hay planes para la meta pero ninguno es aplicable, y que una acción
#aleatoria rara vez resuelve la tarea.
