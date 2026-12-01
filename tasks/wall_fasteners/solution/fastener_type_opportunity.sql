with types as (
  select fastener_type from elt.wall_fasteners.fasteners
  union
  select fastener_type from elt.wall_fasteners.fastener_requirements
),
class_rank as (
  select 'coated carbon steel' as corrosion_class, 1 as class_rank
  union all select '410 stainless', 2
  union all select 'bi-metal 300 series', 3
),
demand as (
  select r.requirement_id, r.fastener_type, r.min_length_mm, r.max_length_mm, r.washer_required, r.head_style,
         cr.class_rank, sf.brand as specified_brand,
         p.installed_area_sqft / 100 * r.fasteners_per_square as pieces,
         case when sf.sku is null or sf.status <> 'active' then 1 else 0 end as is_open
  from elt.wall_fasteners.fastener_requirements r
  join elt.wall_fasteners.wall_products p on p.product_id = r.product_id
  join class_rank cr on cr.corrosion_class = r.required_corrosion_class
  left join elt.wall_fasteners.fasteners sf on sf.sku = r.specified_sku
  where p.status = 'active'
),
totals as (
  select fastener_type, sum(pieces) as demand, sum(case when is_open = 1 then pieces else 0 end) as open_demand
  from demand group by fastener_type
),
spec_brands as (
  select fastener_type, specified_brand, sum(pieces) as pieces
  from demand where is_open = 0 group by fastener_type, specified_brand
),
spec_totals as (
  select fastener_type, sum(pieces) as spec_demand from spec_brands group by fastener_type
),
ranked as (
  select fastener_type, specified_brand, pieces,
         row_number() over (partition by fastener_type order by pieces desc, specified_brand) as rn
  from spec_brands
),
catalog as (
  select fastener_type, count(distinct brand) as num_brands, min(price_per_box / pieces_per_box) as lowest_price
  from elt.wall_fasteners.fasteners where status = 'active' group by fastener_type
),
fits as (
  select distinct d.requirement_id, d.fastener_type, d.pieces
  from demand d
  join elt.wall_fasteners.fasteners f on f.fastener_type = d.fastener_type
  join class_rank fr on fr.corrosion_class = f.corrosion_class
  where d.is_open = 1
    and f.brand = 'Bardiche'
    and f.status = 'active'
    and fr.class_rank >= d.class_rank
    and f.length_mm >= d.min_length_mm
    and f.length_mm <= d.max_length_mm
    and (not d.washer_required or f.has_sealing_washer)
    and (d.head_style is null or f.head_style = d.head_style)
),
fit_totals as (
  select fastener_type, sum(pieces) as fit_demand from fits group by fastener_type
)
select ty.fastener_type,
       coalesce(t.demand, 0) as yearly_fastener_demand,
       coalesce(t.open_demand, 0) as open_fastener_demand,
       k.specified_brand as leading_specified_brand,
       100.0 * k.pieces / st.spec_demand as leading_brand_share_pct,
       coalesce(c.num_brands, 0) as num_brands,
       100.0 * coalesce(ft.fit_demand, 0) / nullif(t.open_demand, 0) as own_brand_fit_pct,
       c.lowest_price as lowest_price_per_piece
from types ty
left join totals t on t.fastener_type = ty.fastener_type
left join spec_totals st on st.fastener_type = ty.fastener_type
left join ranked k on k.fastener_type = ty.fastener_type and k.rn = 1
left join catalog c on c.fastener_type = ty.fastener_type
left join fit_totals ft on ft.fastener_type = ty.fastener_type
