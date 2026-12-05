const fs = require('node:fs');
const path = require('node:path');
const {buildSync} = require('esbuild');
process.chdir(__dirname);
fs.mkdirSync('out', {recursive:true});
fs.cpSync('public','out',{recursive:true});
buildSync({absWorkingDir:__dirname,entryPoints:['src/main.tsx'], bundle:true, minify:true, outfile:'out/console.js',
  jsx:'automatic', nodePaths: (process.env.NODE_PATH || '').split(path.delimiter).filter(Boolean),
  define:{'process.env.NODE_ENV':'"production"'}});

