# Decisiones de coach/

Registro de decisiones, mediciones y ajustes de `coach/` durante la implementación del MVP.

## Rendimiento

(pendiente)

## Umbrales del detector

(pendiente)

## Rulings de la implementación

- `load_config` devuelve el TOML sin resolver rutas; `resolve_path(config_path, value)` resuelve las relativas contra la carpeta del config.
- Motivo: `config_hash` no depende de la máquina y los logs no llevan rutas absolutas.

## Integración

(pendiente)

## Aceptación

(pendiente)
