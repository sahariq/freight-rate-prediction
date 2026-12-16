// Prices a load in the browser with the exported model (export_web.py).
// Same maths as freight/model.py: a linear model for the trends plus trees for lane detail,
// on the log of dollars per mile.

const START = Date.UTC(2025, 0, 1);
const DAY = 86400000;

function linearFeatures(load, marketIndex) {
  const date = new Date(load.date + "T00:00:00Z");
  const month = date.getUTCMonth() + 1;
  const day = date.getUTCDate();
  const weekday = (date.getUTCDay() + 6) % 7; // Monday is 0, as in pandas
  const miles = Math.log(load.distance);
  const tons = load.weight / 10000;
  const f = {
    market_index: marketIndex,
    days: (date.getTime() - START) / DAY / 100,
    quarter_end: month % 3 === 0 ? day / 30 : 0,
    miles,
    miles_2: miles ** 2,
    miles_3: miles ** 3,
    weight: tons,
    weight_2: tons ** 2,
    reefer: load.equipment === "Reefer" ? 1 : 0,
    flatbed: load.equipment === "Flatbed" ? 1 : 0,
  };
  for (let d = 1; d <= 6; d++) f[`weekday_${d}`] = weekday === d ? 1 : 0;
  for (const [name, value] of Object.entries(coordinates(load))) {
    const [centre, scale] = name.endsWith("lat") ? [36, 5] : [-91, 13];
    const position = (value - centre) / scale;
    f[name] = position;
    f[`${name}_2`] = position ** 2;
  }
  return f;
}

function coordinates(load) {
  return {
    pickup_lat: load.pickup_lat,
    pickup_lon: load.pickup_lon,
    delivery_lat: load.delivery_lat,
    delivery_lon: load.delivery_lon,
  };
}

function treeValue(tree, row) {
  let i = 0;
  while (tree.feature[i] !== -1) {
    const x = row[tree.feature[i]];
    const goLeft = x === null || Number.isNaN(x) ? tree.missing_left[i] === 1 : x <= tree.value[i];
    i = goLeft ? tree.left[i] : tree.right[i];
  }
  return tree.value[i];
}

export function makeModel(m) {
  function price(load) {
    const marketIndex = m.market[load.date];
    if (marketIndex === undefined) throw new Error(`No market index for ${load.date}`);
    const [plat, plon] = m.cities[load.pickup];
    const [dlat, dlon] = m.cities[load.delivery];
    const full = {
      ...load,
      weight: Math.abs(load.weight || m.typical_weight),
      pickup_lat: plat,
      pickup_lon: plon,
      delivery_lat: dlat,
      delivery_lon: dlon,
    };
    const f = linearFeatures(full, marketIndex);
    const lin = m.linear;
    let logRate = lin.intercept;
    lin.columns.forEach((name, k) => {
      logRate += ((f[name] - lin.mean[k]) / lin.scale[k]) * lin.coef[k];
    });
    const equipment = { "Dry Van": 0, Reefer: 1, Flatbed: 2 }[full.equipment];
    const values = {
      distance: full.distance,
      weight: full.weight,
      ...coordinates(full),
      equipment,
    };
    const row = m.tree_columns.map((name) => values[name]);
    for (const tree of m.trees) logRate += treeValue(tree, row);
    return Math.exp(logRate) * full.distance;
  }

  // Road miles: the straight-line distance times the usual road-to-straight ratio in the data.
  function distance(pickup, delivery) {
    const miles = Math.round(straightMiles(m.cities[pickup], m.cities[delivery]) * m.road_ratio);
    return { miles: Math.max(miles, 10), known: false };
  }

  return { price, distance, dates: Object.keys(m.market), cities: Object.keys(m.cities).sort() };
}

function straightMiles([lat1, lon1], [lat2, lon2]) {
  const r = 3958.8;
  const toRad = (d) => (d * Math.PI) / 180;
  const a =
    Math.sin(toRad(lat2 - lat1) / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(toRad(lon2 - lon1) / 2) ** 2;
  return 2 * r * Math.asin(Math.sqrt(a));
}
