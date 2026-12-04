// Entry point the harness runs: `node /bot/main.ts` (Node 22 strips
// TypeScript types natively; this file is plain JavaScript syntax, so it
// runs as-is). All logic lives in solver.js; this file only loads it and
// starts the whole-set run.
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { main } = require('./solver.js');

main(process.argv.slice(2));
