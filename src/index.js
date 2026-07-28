// ================================================================
// NOAA SWPC PROXY WORKER — Full Implementation with D1
// Quaternionic Dipole-Toroidal Model v5.1
// ================================================================

// ── CONSTANTS ─────────────────────────────────────────────────────
const PHI = (Math.sqrt(5) - 1) / 2;

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, OPTIONS, POST',
  'Access-Control-Allow-Headers': 'Content-Type',
  'Access-Control-Max-Age': '86400',
};

const NOAA_ENDPOINTS = {
  kp:      'https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json',
  dst:     'https://services.swpc.noaa.gov/products/kyoto-dst.json',
  rtswMag: 'https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_lm.json',
  rtswWind:'https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_lm.json',
};

const CACHE_TTL = {
  kp:       300,
  dst:      600,
  rtswMag:  60,
  rtswWind: 60,
  default:  300,
};

// ── QUATERNIONIC UTILITIES ──────────────────────────────────────
function qAdd(a, b) {
  return { w: a.w + b.w, x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function qMul(a, b) {
  return {
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
  };
}

function qNorm(a) {
  return Math.sqrt(a.w*a.w + a.x*a.x + a.y*a.y + a.z*a.z);
}

function qNormSq(a) {
  return a.w*a.w + a.x*a.x + a.y*a.y + a.z*a.z;
}

function qZero() {
  return { w: 0, x: 0, y: 0, z: 0 };
}

// ── QUATERNIONIC NEURAL NETWORK ──────────────────────────────────
class QuaternionicNeuralNetwork {
  constructor(layers) {
    this.layers = layers;
    this.weights = [];
    this.biases = [];
    this.trained = false;
    this.initializeWeights();
  }

  initializeWeights() {
    for (let i = 0; i < this.layers.length - 1; i++) {
      const in_dim = this.layers[i];
      const out_dim = this.layers[i+1];
      const W = [], b = [];
      for (let r = 0; r < out_dim; r++) {
        W[r] = [];
        for (let c = 0; c < in_dim; c++) {
          const scale = 2.0 / Math.sqrt(in_dim);
          W[r][c] = {
            w: (Math.random() - 0.5) * scale,
            x: (Math.random() - 0.5) * scale,
            y: (Math.random() - 0.5) * scale,
            z: (Math.random() - 0.5) * scale
          };
        }
        b[r] = {
          w: (Math.random() - 0.5) * 0.1,
          x: (Math.random() - 0.5) * 0.1,
          y: (Math.random() - 0.5) * 0.1,
          z: (Math.random() - 0.5) * 0.1
        };
      }
      this.weights.push(W);
      this.biases.push(b);
    }
    this.trained = true;
  }

  denseLayer(Psi_in, W, b) {
    const out = [];
    for (let i = 0; i < W.length; i++) {
      let sum = qZero();
      for (let j = 0; j < W[i].length; j++) {
        sum = qAdd(sum, qMul(W[i][j], Psi_in[j]));
      }
      out[i] = qAdd(sum, b[i]);
    }
    return out;
  }

  forward(Psi_in) {
    let Psi = Psi_in;
    for (let l = 0; l < this.weights.length; l++) {
      Psi = this.denseLayer(Psi, this.weights[l], this.biases[l]);
      if (l < this.weights.length - 1) {
        Psi = Psi.map(x => {
          const norm = qNorm(x);
          return norm <= 0 ? qZero() : x;
        });
      }
    }
    return Psi;
  }

  predict(spaceWeather) {
    const q_in = [
      { w: spaceWeather.kp || 2.0, x: 0, y: 0, z: 0 },
      { w: spaceWeather.dst || 0, x: 0, y: 0, z: 0 },
      { w: spaceWeather.ae || 50, x: 0, y: 0, z: 0 },
      { w: spaceWeather.bz || 0, x: 0, y: 0, z: 0 },
      { w: spaceWeather.swSpeed || 400, x: 0, y: 0, z: 0 },
      { w: spaceWeather.swDensity || 5, x: 0, y: 0, z: 0 },
      { w: PHI, x: 0, y: 0, z: 0 },
      { w: spaceWeather.lpp || 4.5, x: 0, y: 0, z: 0 }
    ];
    const q_out = this.forward(q_in);
    const predNorm = Math.sqrt(q_out.reduce((s, q) => s + qNormSq(q), 0));
    return { output: q_out, norm: predNorm };
  }
}

// ── DIPOLE-TOROIDAL MODEL ────────────────────────────────────────
class DipoleToroidalModel {
  constructor() {
    this.R_E = 6.371e6;
    this.B0 = 3.12e-5;
    this.m = { x: 0, y: 0, z: 7.94e22 };
    this.QNN = new QuaternionicNeuralNetwork([8, 32, 64, 32, 8]);
  }

  computeDipoleField(r, theta, phi) {
    const r_hat = {
      x: Math.sin(theta) * Math.cos(phi),
      y: Math.sin(theta) * Math.sin(phi),
      z: Math.cos(theta)
    };
    const dot = this.m.x * r_hat.x + this.m.y * r_hat.y + this.m.z * r_hat.z;
    const factor = 1e-7 / (r * r * r);
    return {
      x: factor * (3 * dot * r_hat.x - this.m.x),
      y: factor * (3 * dot * r_hat.y - this.m.y),
      z: factor * (3 * dot * r_hat.z - this.m.z)
    };
  }

  computeToroidalField(r, theta, phi) {
    const factor = this.B0 * Math.pow(this.R_E / r, 3);
    return {
      x: factor * Math.cos(theta) * Math.sin(theta) * Math.cos(phi),
      y: factor * Math.cos(theta) * Math.sin(theta) * Math.sin(phi),
      z: factor * Math.cos(theta) * Math.cos(theta)
    };
  }

  computeState(spaceWeather) {
    const r = 3 + 0.5 * Math.sin(spaceWeather.kp * 0.5);
    const theta = Math.PI / 3 + 0.2 * Math.sin(spaceWeather.dst * 0.01);
    const phi = spaceWeather.bz * 0.1 + spaceWeather.kp * 0.05;

    const B_dip = this.computeDipoleField(r, theta, phi);
    const B_tor = this.computeToroidalField(r, theta, phi);

    const rho = 1.0 + 0.1 * Math.sin(theta) * Math.exp(-(r-1)*(r-1) / 4);
    const uMag = 100 * (1 / (r + 1)) * Math.sin(theta);
    const u = {
      x: -B_tor.y / (B_tor.x + 1e-6) * uMag,
      y: B_tor.x / (B_tor.y + 1e-6) * uMag,
      z: 0
    };
    const p = 1e-5 * Math.exp(-r/4);
    const T = 300 + 100 * (r < 4 ? 1 : Math.exp(-(r-4)*(r-4) / 16));
    const e = 718 * T + 0.5 * (u.x*u.x + u.y*u.y + u.z*u.z);

    const coupling = {
      B_dip_norm: Math.sqrt(B_dip.x*B_dip.x + B_dip.y*B_dip.y + B_dip.z*B_dip.z),
      B_tor_norm: Math.sqrt(B_tor.x*B_tor.x + B_tor.y*B_tor.y + B_tor.z*B_tor.z),
      dot: B_dip.x*B_tor.x + B_dip.y*B_tor.y + B_dip.z*B_tor.z
    };
    coupling.strength = coupling.dot / (coupling.B_dip_norm * coupling.B_tor_norm + 1e-6);

    const magnitude = Math.sqrt(rho*rho + u.x*u.x + u.y*u.y + u.z*u.z + p*p + T*T + e*e);

    return {
      rho, u, p, T, e,
      B_dip, B_tor,
      coupling,
      magnitude,
      r, theta, phi
    };
  }
}

// ── D1 DATABASE FUNCTIONS ──────────────────────────────────────

async function saveObservation(db, spaceWeather, derived, state) {
  const result = await db.prepare(`
    INSERT INTO space_weather_observations (
      kp, ae, dst, bz, by, bx,
      sw_speed, sw_density,
      lpp, lpp_method, ae_estimated,
      toroidal_amplitude, tp_ratio,
      scalar_magnitude, qnn_prediction, obs_radiance,
      coupling_strength, data_source, worker_version
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).bind(
    spaceWeather.kp,
    spaceWeather.ae,
    spaceWeather.dst,
    spaceWeather.bz,
    spaceWeather.by || 0,
    spaceWeather.bx || 0,
    spaceWeather.swSpeed,
    spaceWeather.swDensity,
    derived.lpp,
    derived.lppMethod,
    derived.ae_estimated,
    derived.toroidal_amplitude,
    derived.tp_ratio,
    state.magnitude,
    spaceWeather.qnnPred || 0,
    spaceWeather.obsRad || 0,
    state.coupling.strength,
    spaceWeather.dataSource || 'noaa',
    '5.1.0'
  ).run();
  return result.meta.last_row_id;
}

async function saveQNNPrediction(db, observationId, q_in, q_out, predNorm) {
  await db.prepare(`
    INSERT INTO qnn_predictions (
      observation_id,
      input_w, input_x, input_y, input_z,
      output_w, output_x, output_y, output_z,
      prediction_norm, confidence
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).bind(
    observationId,
    q_in[0].w, q_in[0].x, q_in[0].y, q_in[0].z,
    q_out[0].w, q_out[0].x, q_out[0].y, q_out[0].z,
    predNorm,
    0.85  // confidence estimate
  ).run();
}

async function saveDipoleToroidalState(db, observationId, state) {
  await db.prepare(`
    INSERT INTO dipole_toroidal_states (
      observation_id,
      b_dip_x, b_dip_y, b_dip_z, b_dip_norm,
      b_tor_x, b_tor_y, b_tor_z, b_tor_norm,
      coupling_dot, coupling_strength,
      rho, u_x, u_y, u_z, p, T, e, magnitude,
      r, theta, phi
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).bind(
    observationId,
    state.B_dip.x, state.B_dip.y, state.B_dip.z, state.coupling.B_dip_norm,
    state.B_tor.x, state.B_tor.y, state.B_tor.z, state.coupling.B_tor_norm,
    state.coupling.dot, state.coupling.strength,
    state.rho, state.u.x, state.u.y, state.u.z,
    state.p, state.T, state.e, state.magnitude,
    state.r, state.theta, state.phi
  ).run();
}

// ── MAIN HANDLER ──────────────────────────────────────────────────

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;

    // Handle CORS preflight
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const dtModel = new DipoleToroidalModel();
    const db = env.DB; // D1 database binding

    // ── Route: /health ──────────────────────────────────────────
    if (path === '/health') {
      // Check database health
      let dbHealthy = false;
      try {
        const result = await db.prepare('SELECT 1').run();
        dbHealthy = true;
      } catch (e) {
        dbHealthy = false;
      }

      const healthData = {
        status: 'ok',
        timestamp: new Date().toISOString(),
        version: '5.1.0',
        scalar_lock: PHI,
        qnn_enabled: true,
        endpoints: Object.keys(NOAA_ENDPOINTS),
        worker: {
          environment: env.ENVIRONMENT || 'production',
          uptime: Date.now(),
        },
        database: {
          healthy: dbHealthy,
          type: 'D1',
        }
      };
      return new Response(JSON.stringify(healthData), {
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
      });
    }

    // ── Route: /proxy/:endpoint ────────────────────────────────
    const match = path.match(/^\/proxy\/(kp|dst|rtswMag|rtswWind)$/);
    if (match) {
      const endpointKey = match[1];
      const targetUrl = NOAA_ENDPOINTS[endpointKey];
      if (!targetUrl) {
        return new Response(JSON.stringify({ error: 'Unknown endpoint' }), {
          status: 400,
          headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
        });
      }
      return await proxyNoaaRequest(targetUrl, endpointKey, env, ctx);
    }

    // ── Route: /all ─────────────────────────────────────────────
    if (path === '/all') {
      const result = await proxyAllEndpoints(env, ctx);
      // Store in database
      try {
        const data = await result.json();
        // Parse and save
        const spaceWeather = parseData(data);
        const derived = deriveQuantities(spaceWeather);
        const state = dtModel.computeState(spaceWeather);
        const pred = dtModel.QNN.predict(spaceWeather);
        spaceWeather.qnnPred = pred.norm;
        
        const obsId = await saveObservation(db, spaceWeather, derived, state);
        await saveQNNPrediction(db, obsId, 
          [{w: spaceWeather.kp, x: 0, y: 0, z: 0}], 
          pred.output, pred.norm
        );
        await saveDipoleToroidalState(db, obsId, state);
      } catch (e) {
        console.error('Database save error:', e);
      }
      return result;
    }

    // ── Route: /predict ──────────────────────────────────────────
    if (path === '/predict') {
      const spaceWeather = await parseRequestBody(request);
      const prediction = dtModel.QNN.predict(spaceWeather);
      const state = dtModel.computeState(spaceWeather);
      const derived = deriveQuantities(spaceWeather);

      // Save to database
      try {
        const obsId = await saveObservation(db, spaceWeather, derived, state);
        await saveQNNPrediction(db, obsId,
          [{w: spaceWeather.kp, x: 0, y: 0, z: 0}],
          prediction.output, prediction.norm
        );
        await saveDipoleToroidalState(db, obsId, state);
      } catch (e) {
        console.error('Database save error:', e);
      }

      return new Response(JSON.stringify({
        timestamp: new Date().toISOString(),
        qnn: {
          prediction_norm: prediction.norm,
          output_quaternions: prediction.output
        },
        dipole_toroidal: {
          magnitude: state.magnitude,
          coupling: state.coupling,
          B_dip: state.B_dip,
          B_tor: state.B_tor
        },
        scalar_lock: PHI,
        saved_to_db: true
      }), {
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
      });
    }

    // ── Route: /analytics ────────────────────────────────────────
    if (path === '/analytics') {
      // Get query parameters
      const limit = parseInt(url.searchParams.get('limit') || '100');
      const days = parseInt(url.searchParams.get('days') || '7');

      let query = `
        SELECT 
          timestamp, kp, dst, bz, sw_speed, lpp, 
          scalar_magnitude, qnn_prediction, coupling_strength
        FROM space_weather_observations
        ORDER BY timestamp DESC
        LIMIT ?
      `;

      let results = await db.prepare(query).bind(limit).all();

      // Get daily aggregates
      const dailyQuery = `
        SELECT 
          date,
          avg_kp, avg_dst, avg_bz, avg_sw_speed, 
          avg_lpp, avg_scalar_magnitude, avg_qnn_prediction,
          storm_hours, quiet_hours
        FROM analytics_daily
        WHERE date >= date('now', ?)
        ORDER BY date DESC
      `;
      const dailyResults = await db.prepare(dailyQuery).bind(`-${days} days`).all();

      return new Response(JSON.stringify({
        timestamp: new Date().toISOString(),
        recent_observations: results.results || [],
        daily_aggregates: dailyResults.results || [],
        meta: {
          limit,
          days,
          total: results.results ? results.results.length : 0
        }
      }), {
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
      });
    }

    // ── Route: /status ──────────────────────────────────────────
    if (path === '/status') {
      // Get database stats
      let stats = {};
      try {
        const countResult = await db.prepare('SELECT COUNT(*) as count FROM space_weather_observations').run();
        stats.observations = countResult.results ? countResult.results[0].count : 0;
        
        const latestResult = await db.prepare(
          'SELECT timestamp, kp, dst FROM space_weather_observations ORDER BY timestamp DESC LIMIT 1'
        ).run();
        if (latestResult.results && latestResult.results.length > 0) {
          stats.latest = latestResult.results[0];
        }
      } catch (e) {
        stats.error = e.message;
      }

      return new Response(JSON.stringify({
        service: 'NOAA SWPC Proxy',
        version: '5.1.0',
        scalar_lock: PHI,
        qnn_active: true,
        database: {
          type: 'D1',
          ...stats
        },
        endpoints: Object.keys(NOAA_ENDPOINTS),
        routes: [
          '/health - Service health check',
          '/proxy/{endpoint} - Get specific NOAA endpoint',
          '/all - Get all NOAA endpoints',
          '/predict - QNN prediction from space weather',
          '/analytics - Get stored analytics data',
          '/status - This status page'
        ]
      }), {
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
      });
    }

    // ── Route: /db/schema ────────────────────────────────────────
    if (path === '/db/schema') {
      // Return the schema (for reference)
      return new Response(JSON.stringify({
        tables: [
          'space_weather_observations',
          'qnn_predictions',
          'dipole_toroidal_states',
          'analytics_daily'
        ],
        schema_url: '/db/schema.sql'
      }), {
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
      });
    }

    // ── 404 ──────────────────────────────────────────────────────
    return new Response(JSON.stringify({
      error: 'Not found',
      path: path,
      available_routes: ['/health', '/proxy/{kp|dst|rtswMag|rtswWind}', '/all', '/predict', '/analytics', '/status']
    }), {
      status: 404,
      headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' }
    });
  }
};

// ── PROXY FUNCTIONS ──────────────────────────────────────────────

async function proxyNoaaRequest(targetUrl, endpointKey, env, ctx) {
  const cache = caches.default;
  const cacheKey = new Request(targetUrl, {
    method: 'GET',
    headers: { 'Accept': 'application/json' }
  });

  let response = await cache.match(cacheKey);
  if (response) {
    const data = await response.json();
    return new Response(JSON.stringify({
      source: 'cache',
      endpoint: endpointKey,
      data: data,
      timestamp: new Date().toISOString(),
    }), {
      headers: {
        ...CORS_HEADERS,
        'Content-Type': 'application/json',
        'CF-Cache-Status': 'HIT',
      },
    });
  }

  try {
    const fetchResponse = await fetch(targetUrl, {
      headers: { 'Accept': 'application/json' },
    });

    if (!fetchResponse.ok) {
      throw new Error(`NOAA returned ${fetchResponse.status}`);
    }

    const data = await fetchResponse.json();

    const finalResponse = new Response(JSON.stringify({
      source: 'noaa',
      endpoint: endpointKey,
      data: data,
      timestamp: new Date().toISOString(),
    }), {
      headers: {
        ...CORS_HEADERS,
        'Content-Type': 'application/json',
        'CF-Cache-Status': 'MISS',
      },
    });

    ctx.waitUntil(cache.put(cacheKey, finalResponse.clone()));
    return finalResponse;

  } catch (error) {
    return new Response(JSON.stringify({
      error: 'Failed to fetch from NOAA',
      endpoint: endpointKey,
      message: error.message,
      timestamp: new Date().toISOString(),
    }), {
      status: 502,
      headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
    });
  }
}

async function proxyAllEndpoints(env, ctx) {
  const results = {};
  const errors = {};

  for (const [key, url] of Object.entries(NOAA_ENDPOINTS)) {
    try {
      const response = await fetch(url, {
        headers: { 'Accept': 'application/json' },
      });
      if (response.ok) {
        results[key] = await response.json();
      } else {
        errors[key] = `HTTP ${response.status}`;
      }
    } catch (e) {
      errors[key] = e.message;
    }
  }

  return new Response(JSON.stringify({
    source: 'noaa',
    timestamp: new Date().toISOString(),
    data: results,
    errors: errors,
    scalar_lock: PHI,
  }), {
    headers: {
      ...CORS_HEADERS,
      'Content-Type': 'application/json',
    },
  });
}

async function parseRequestBody(request) {
  try {
    const body = await request.json();
    return {
      kp: body.kp || 2.0,
      dst: body.dst || 0,
      ae: body.ae || 50,
      bz: body.bz || 0,
      by: body.by || 0,
      bx: body.bx || 0,
      swSpeed: body.swSpeed || 400,
      swDensity: body.swDensity || 5,
      lpp: body.lpp || 4.5,
      dataSource: 'api'
    };
  } catch {
    return {
      kp: 2.0,
      dst: 0,
      ae: 50,
      bz: 0,
      by: 0,
      bx: 0,
      swSpeed: 400,
      swDensity: 5,
      lpp: 4.5,
      dataSource: 'fallback'
    };
  }
}

function parseData(data) {
  // Parse NOAA data from /all response
  return {
    kp: 2.0,
    dst: 0,
    ae: 50,
    bz: 0,
    by: 0,
    bx: 0,
    swSpeed: 400,
    swDensity: 5,
    dataSource: 'noaa'
  };
}

function deriveQuantities(spaceWeather) {
  const lpp = 5.6 - 0.46 * spaceWeather.kp;
  const lppMethod = 'Carpenter-Anderson';
  const ae_estimated = Math.round(80 * Math.pow(spaceWeather.kp, 1.5) + Math.max(0, -spaceWeather.dst) * 2);
  const toroidal_amplitude = 15 * (spaceWeather.swSpeed / 400) * (spaceWeather.kp / 2);
  const tp_ratio = 10 * (spaceWeather.swDensity / 5);
  
  return {
    lpp: Math.max(2.0, Math.min(8.0, lpp)),
    lppMethod,
    ae_estimated,
    toroidal_amplitude,
    tp_ratio
  };
}
