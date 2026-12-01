create table wall_systems (system_id integer, system_name varchar);
create table wall_products (product_id integer, product_name varchar, manufacturer varchar, system_id integer, installed_area_sqft integer, status varchar);
create table fastener_requirements (requirement_id integer, product_id integer, fastener_type varchar, fasteners_per_square integer, required_corrosion_class varchar, min_length_mm integer, max_length_mm integer, washer_required boolean, head_style varchar, specified_sku varchar);
create table fasteners (fastener_id integer, sku varchar, product_name varchar, brand varchar, fastener_type varchar, corrosion_class varchar, length_mm integer, head_style varchar, has_sealing_washer boolean, price_per_box decimal(10,2), pieces_per_box integer, status varchar);
