-- Run this once in your Supabase Dashboard -> SQL Editor
-- Creates user_profiles and grid_snapshots tables with Row-Level Security (RLS)

create table if not exists public.user_profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    email text not null,
    full_name text,
    role text default 'TPCODL Operator',
    created_at timestamptz default now()
);

create table if not exists public.grid_snapshots (
    id bigint generated always as identity primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    cluster_name text not null,
    peak_voltage_pu numeric(6,4) not null,
    peak_reverse_kw numeric(8,1) not null,
    bess_kwh numeric(8,1) not null,
    cloud_drop_pct integer not null default 0,
    created_at timestamptz default now()
);

alter table public.user_profiles enable row level security;
alter table public.grid_snapshots enable row level security;

create policy "Users can read own profile"
    on public.user_profiles for select
    using (auth.uid() = id);

create policy "Users can upsert own profile"
    on public.user_profiles for insert
    with check (auth.uid() = id);

create policy "Users can update own profile"
    on public.user_profiles for update
    using (auth.uid() = id);

create policy "Users can read own grid snapshots"
    on public.grid_snapshots for select
    using (auth.uid() = user_id);

create policy "Users can insert own grid snapshots"
    on public.grid_snapshots for insert
    with check (auth.uid() = user_id);

-- 15-Minute Automated Feeder Telemetry Archive (for Date/Time/Duration History Queries)
create table if not exists public.feeder_telemetry_15min (
    id bigint generated always as identity primary key,
    recorded_at timestamptz not null,
    cluster_name text not null,
    solar_kw numeric(8,2) not null default 0,
    load_kw numeric(8,2) not null default 0,
    net_load_kw numeric(8,2) not null default 0,
    reverse_flow_kw numeric(8,2) not null default 0,
    voltage_pu numeric(6,4) not null default 1.0,
    bess_kw numeric(8,2) not null default 0,
    bess_soc_pct numeric(5,1) not null default 50.0,
    ghi_wm2 numeric(7,1) not null default 0,
    cloud_cover_pct numeric(5,1) not null default 0,
    temp_c numeric(5,1) not null default 30.0,
    sldc_freq_hz numeric(5,2) not null default 50.0,
    tpcodl_demand_mw numeric(8,1) not null default 1480.0,
    created_at timestamptz default now(),
    constraint uq_feeder_cluster_time unique (cluster_name, recorded_at)
);

create index if not exists idx_feeder_telemetry_lookup
    on public.feeder_telemetry_15min (cluster_name, recorded_at desc);

alter table public.feeder_telemetry_15min enable row level security;

drop policy if exists "Public read 15min telemetry" on public.feeder_telemetry_15min;
create policy "Public read 15min telemetry"
    on public.feeder_telemetry_15min for select
    using (true);

drop policy if exists "Public upsert 15min telemetry" on public.feeder_telemetry_15min;
create policy "Public upsert 15min telemetry"
    on public.feeder_telemetry_15min for insert
    with check (true);

drop policy if exists "Public update 15min telemetry" on public.feeder_telemetry_15min;
create policy "Public update 15min telemetry"
    on public.feeder_telemetry_15min for update
    using (true);
