const fs = require('fs');
const { engineFrom } = require('./eg_common.js');
const { loadNet } = require('./eg_net.js');
(async () => {
    const net = await loadNet('sum7');
    const rows = fs.readFileSync(process.argv[2], 'utf8').trim().split('\n');
    let n = 0; const out = [];
    for (const l of rows) { const r = JSON.parse(l); const e = engineFrom(net.sd, r.state);
        if (e.sealStart >= 0 || e.sideSealed()) { out.push(l); n++; } }
    fs.writeFileSync(process.argv[3], out.join('\n') + '\n');
    console.log(n, 'of', rows.length);
})();
