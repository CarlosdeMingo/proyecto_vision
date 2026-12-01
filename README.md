# Smart Inventory · Proyecto Final de Visión por Ordenador

Máquina expendedora controlada por visión artificial. El sistema se **desbloquea con una contraseña visual** (una secuencia de 4 figuras geométricas mostradas a la cámara) y después **gestiona pedidos de bebidas**: el usuario indica por terminal qué quiere y el sistema **detecta, sigue y cuenta** las bebidas que cruzan una línea en la zona de salida hasta completar el pedido.

Hecho en Python con **OpenCV** y **NumPy**, usando un móvil como webcam con **Iriun Webcam**.

```mermaid
flowchart LR
    A[Cámara calibrada] --> B[Corrección de distorsión]
    B --> C{Contraseña visual}
    C -- incorrecta --> C
    C -- acceso concedido --> D[Fondo y zona de paso]
    D --> E[Detección y seguimiento]
    E --> F[Pedidos: entregadas, faltan, sobrantes]
```

## Estructura

```
proyecto_vision/
├── calibration/camera_params.npz   # parámetros de la cámara (se genera al calibrar)
├── calibration_chess_images/       # fotos del tablero de calibración
└── src/
    ├── main.py                     # programa principal: seguridad → detector → máquina
    ├── calibracion.py              # captura de fotos y calibración de la cámara
    ├── gestion_camara.py           # carga de parámetros, apertura de cámara y frames sin distorsión
    ├── gestion_seguridad.py        # enlaza main.py con el sistema de seguridad
    ├── sistema_seguridad.py        # contraseña con figuras geométricas
    ├── deteccion_objetos.py        # fondo, color HSV, seguimiento y cruce de línea
    ├── gestion_pedidos.py          # pedido, bebidas entregadas, previas y sobrantes
    ├── maquina_expendedora.py      # bucle principal y estados del pedido
    ├── interfaz.py                 # ventana con la imagen y el panel de estado
    └── test_camera.py              # utilidad: comprobar que la cámara se abre
```

## Requisitos e instalación

- Python 3.9 o superior
- Un móvil con **Iriun Webcam** (o cualquier cámara) y un tablero de ajedrez impreso para calibrar

```bash
git clone https://github.com/CarlosdeMingo/proyecto_vision.git
cd proyecto_vision
pip install opencv-python numpy
```

Crea `src/contrasena.txt` con 4 figuras, una por línea (el fichero no se sube al repositorio). Figuras disponibles: `TRIANGULO`, `CUADRADO`, `PENTAGONO`, `HEXAGONO`, `CIRCULO`, `ESTRELLA`, `CRUZ`.

```
TRIANGULO
CIRCULO
ESTRELLA
CUADRADO
```

### Configuración de la cámara

El índice de la cámara está fijado a `1` (la cámara de Iriun en nuestro equipo). Si la tuya tiene otro índice, cámbialo en `CAMERA_INDEX` de `src/calibracion.py` (lo reutiliza `gestion_camara.py`). El programa exige que la cámara entregue la misma resolución con la que se calibró; si no coincide, se detiene con un mensaje de error.

## Uso

Siempre desde la raíz del proyecto:

```bash
python src/calibracion.py   # solo la primera vez
python src/main.py          # sistema completo
```

### 1. Calibración

Tablero de 9×6 esquinas interiores con casillas de 30 mm. Si ya hay al menos 10 fotos en `calibration_chess_images/`, solo se calibra. Si no, se capturan 19 fotos: `ESPACIO` guarda la foto cuando se detecta el tablero y `ESC` cancela. Al terminar se guarda `calibration/camera_params.npz`. Para repetir la captura, vacía antes la carpeta de fotos.

### 2. Sistema completo

1. **Seguridad:** enseña las figuras de una en una dentro del recuadro verde, retirando la tarjeta entre figura y figura. `r` borra la secuencia y `q` sale.
2. **Fondo:** con la zona de paso vacía, pulsa `ESPACIO`.
3. **Zona de paso:** márcala con el ratón y pulsa `ENTER` (sin marcar, se usa toda la imagen).
4. **Pedido:** en la terminal escribe 3 dígitos, uno por bebida y en este orden: Coca-Cola, Powerade, Fanta. Por ejemplo, `201` son 2 Coca-Cola, 0 Powerade y 1 Fanta. `q` sale.
5. **Entrega:** cada bebida cuenta una sola vez al cruzar la línea amarilla. Si pasan bebidas de más o que no se habían pedido, quedan como **sobrantes** y se descuentan automáticamente del siguiente pedido.
6. **Fin del pedido:** al completarse, la terminal pregunta si quieres otro (`y`/`n`). Con `y`, el sistema espera a que la zona quede vacía y vuelve a pedir un pedido.

Teclas en la ventana de la máquina: `q` o `ESC` salir · `m` ver la máscara de detección · `l` girar la línea de cruce (solo con la zona vacía).

El panel inferior muestra por bebida: pedido, previas (ya disponibles de pedidos anteriores), nuevas, total, faltan y sobrantes.

## Cómo funciona

- **Calibración:** `cv2.calibrateCamera` con las fotos del tablero. Los mapas de corrección se calculan una vez y se aplican con `cv2.remap` en cada frame.
- **Figuras:** recorte central, umbral de Otsu, contorno más grande y clasificación por número de vértices (la circularidad distingue el círculo). Una figura se confirma tras 10 frames seguidos.
- **Detección de bebidas:** diferencia con la foto del fondo (compensando cambios de exposición con la mediana), máscara de color en HSV por bebida y filtrado por área.
- **Seguimiento:** cada mancha se asocia al objeto más cercano del mismo tipo. La bebida se cuenta cuando pasa de un lado de la línea al otro, tras verse un mínimo de frames.

Los umbrales de color y de detección están al principio de `deteccion_objetos.py` y se ajustaron con nuestra cámara e iluminación; con otras condiciones puede hacer falta retocarlos.

## Autores

- *Diego Bertolín*
- *Carlos de Mingo*
