const fs = require('node:fs');
const path = require('node:path');
const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8');
let html = read('template.html').replace('<!-- LICENSE -->', () => read('LICENSE'));
for (const [marker, file] of [['ENGINE','engine.js'],['BENCHMARKS','benchmarks.js'],['LAB','lab.js']]) {
  html = html.replace('/* '+marker+' */', () => read(file).split('// Node-only entry point')[0]);
}
fs.writeFileSync(path.join(__dirname,'index.html'),html);
console.log('Built index.html');
