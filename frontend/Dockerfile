FROM node:20-slim

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Production build at image-build time, not dev mode at runtime: source isn't bind-mounted
# into the container (a code change already needs a full rebuild either way), so dev mode
# buys nothing here - only the Next.js dev indicator badge, slower responses, and a larger
# memory footprint. `npm run build` was already how this app got verified in development.
RUN npm run build

EXPOSE 3000

CMD ["npm", "start"]
