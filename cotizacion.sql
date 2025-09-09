-- DuckDB: lectura directa de CSV, limpieza, join, validación de stock, totales y export

-- 1) Fuentes: lee CSVs con tipos como texto para limpiar a mano
WITH
catalogo_raw AS (
  SELECT *
  FROM read_csv_auto('/Users/iansaura/Desktop/Codes/camilo-python/cotizacion/catalogo_productos_raw.csv',
                     HEADER=TRUE, ALL_VARCHAR=TRUE)
),
pedido_raw AS (
  SELECT *
  FROM read_csv_auto('/Users/iansaura/Desktop/Codes/camilo-python/cotizacion/pedido_cliente.csv',
                     HEADER=TRUE, ALL_VARCHAR=TRUE)
),

-- 2) Limpieza y normalización
cleaned_catalogo AS (
  SELECT DISTINCT
    TRIM(Product_ID)                              AS Product_ID,
    LOWER(TRIM(Category))                         AS Category,
    LOWER(TRIM(Product_Name))                     AS Product_Name,
    LOWER(TRIM(Currency))                         AS Currency,
    -- Quita no-dígitos y castea a número
    NULLIF(regexp_replace(Unit_Price_COP, '[^0-9]', ''), '')::DOUBLE AS Unit_Price_COP
  FROM catalogo_raw
),
pedido_num AS (
  SELECT
    TRIM(Product_ID)                                           AS Product_ID,
    NULLIF(TRIM(Requested_Qty), '')::DOUBLE                   AS Requested_Qty,
    COALESCE(NULLIF(TRIM(Stock), '')::DOUBLE, 0)              AS Stock,
    TRIM(Supplier_Name)                                        AS Supplier_Name,
    TRIM(City)                                                 AS City,
    -- IVA por defecto 0.19 si viene vacío
    COALESCE(NULLIF(TRIM(VAT_Rate), '')::DOUBLE, 0.19)        AS VAT_Rate
  FROM pedido_raw
),

-- 3) Join y cálculos por línea
pedido_completo AS (
  SELECT
    c.Product_ID,
    c.Product_Name,
    c.Category,
    c.Currency,
    c.Unit_Price_COP,
    p.Requested_Qty,
    p.Stock,
    p.Supplier_Name,
    p.City,
    p.VAT_Rate
  FROM cleaned_catalogo c
  INNER JOIN pedido_num p
    ON c.Product_ID = p.Product_ID
),
lineas AS (
  SELECT
    *,
    (Requested_Qty * Unit_Price_COP)                      AS Line_Subtotal,
    (Requested_Qty * Unit_Price_COP) * VAT_Rate           AS Line_VAT,
    (Requested_Qty * Unit_Price_COP) * (1 + VAT_Rate)     AS Line_Total
  FROM pedido_completo
)

-- 4) RESULTADO: Productos con stock insuficiente (equivalente a 'faltantes')
SELECT
  Product_ID,
  Product_Name,
  Requested_Qty,
  Stock,
  CAST(GREATEST(Requested_Qty - Stock, 0) AS INTEGER) AS Falta
FROM lineas
WHERE Stock < Requested_Qty
ORDER BY Product_ID;

-- 5) RESULTADO: Resumen de totales (subtotal, IVA, total)
WITH resumen AS (
  SELECT
    SUM(Line_Subtotal) AS tot_sub,
    SUM(Line_VAT)      AS tot_iva,
    SUM(Line_Total)    AS tot_tot
  FROM lineas
)
SELECT
  tot_sub AS Subtotal_COP,
  tot_iva AS IVA_COP,
  tot_tot AS Total_COP
FROM resumen;

-- 6) RESULTADO: Salida equivalente a 'cotizacion_simple.csv'
SELECT
  Product_ID,
  Product_Name,
  Requested_Qty,
  Unit_Price_COP,
  VAT_Rate,
  Line_Subtotal,
  Line_VAT,
  Line_Total,
  Supplier_Name,
  City
FROM lineas
ORDER BY Product_ID;

-- 7) Exportar a CSV (ejecutar en DuckDB)
COPY (
  SELECT
    Product_ID,
    Product_Name,
    Requested_Qty,
    Unit_Price_COP,
    VAT_Rate,
    Line_Subtotal,
    Line_VAT,
    Line_Total,
    Supplier_Name,
    City
  FROM lineas
  ORDER BY Product_ID
) TO '/Users/iansaura/Desktop/Codes/camilo-python/cotizacion_simple.csv' (HEADER, DELIMITER ',');