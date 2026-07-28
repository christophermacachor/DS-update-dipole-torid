-- ================================================================
-- D1 Database Schema for NOAA Space Weather Analytics
-- Quaternionic Dipole-Toroidal Model v5.1
-- ================================================================

-- ── Space Weather Observations ──────────────────────────────────
CREATE TABLE IF NOT EXISTS space_weather_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- NOAA SWPC data
    kp REAL,
    ae INTEGER,
    dst INTEGER,
    bz REAL,
    by REAL,
    bx REAL,
    sw_speed REAL,
    sw_density REAL,
    
    -- Derived quantities
    lpp REAL,
    lpp_method TEXT,
    ae_estimated INTEGER,
    toroidal_amplitude REAL,
    tp_ratio REAL,
    
    -- Quaternionic state
    scalar_magnitude REAL,
    qnn_prediction REAL,
    obs_radiance REAL,
    coupling_strength REAL,
    
    -- Status flags
    data_source TEXT,  -- 'noaa', 'cache', 'fallback'
    worker_version TEXT
);

-- ── QNN Predictions ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS qnn_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- Input quaternionic state
    input_w REAL,
    input_x REAL,
    input_y REAL,
    input_z REAL,
    
    -- Output quaternionic state
    output_w REAL,
    output_x REAL,
    output_y REAL,
    output_z REAL,
    
    -- Prediction metrics
    prediction_norm REAL,
    confidence REAL,
    
    -- Foreign key to observation
    observation_id INTEGER,
    FOREIGN KEY (observation_id) REFERENCES space_weather_observations(id)
);

-- ── Dipole-Toroidal States ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS dipole_toroidal_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- Dipole field
    b_dip_x REAL,
    b_dip_y REAL,
    b_dip_z REAL,
    b_dip_norm REAL,
    
    -- Toroidal field
    b_tor_x REAL,
    b_tor_y REAL,
    b_tor_z REAL,
    b_tor_norm REAL,
    
    -- Coupling
    coupling_dot REAL,
    coupling_strength REAL,
    
    -- Scalar components
    rho REAL,
    u_x REAL,
    u_y REAL,
    u_z REAL,
    p REAL,
    T REAL,
    e REAL,
    magnitude REAL,
    
    -- Position in field
    r REAL,
    theta REAL,
    phi REAL,
    
    -- Foreign key to observation
    observation_id INTEGER,
    FOREIGN KEY (observation_id) REFERENCES space_weather_observations(id)
);

-- ── Analytics Aggregations ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS analytics_daily (
    date DATE PRIMARY KEY,
    
    -- Counts
    observation_count INTEGER,
    qnn_prediction_count INTEGER,
    
    -- Averages
    avg_kp REAL,
    avg_dst REAL,
    avg_bz REAL,
    avg_sw_speed REAL,
    avg_lpp REAL,
    avg_scalar_magnitude REAL,
    avg_qnn_prediction REAL,
    
    -- Extremes
    max_kp REAL,
    min_dst REAL,
    max_sw_speed REAL,
    min_lpp REAL,
    max_scalar_magnitude REAL,
    
    -- Storm statistics
    storm_hours INTEGER,  -- hours with Kp >= 5
    quiet_hours INTEGER,  -- hours with Kp < 3
    
    -- Computed at end of day
    computed_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- ── Indexes for performance ──────────────────────────────────────
CREATE INDEX idx_observations_timestamp ON space_weather_observations(timestamp);
CREATE INDEX idx_observations_kp ON space_weather_observations(kp);
CREATE INDEX idx_observations_dst ON space_weather_observations(dst);
CREATE INDEX idx_qnn_timestamp ON qnn_predictions(timestamp);
CREATE INDEX idx_dt_timestamp ON dipole_toroidal_states(timestamp);
CREATE INDEX idx_analytics_date ON analytics_daily(date);
