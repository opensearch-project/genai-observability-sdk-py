#!/bin/sh
# TEST ONLY. Generates throwaway TLS material for the opensearch-secure integration test node.
# Never use these certificates or keys anywhere real. Output goes to /certs (bind-mounted from
# integration/stack/secure/certs/, gitignored). Idempotent: does nothing when all files exist.
#
#   root-ca.pem / root-ca-key.pem   test CA that signs everything below
#   node.pem / node-key.pem         CN=localhost, SAN DNS:localhost, IP:127.0.0.1, DNS:opensearch-secure
#   admin.pem / admin-key.pem       CN=sdkts-it-admin (plugins.security.authcz.admin_dn, securityadmin)
#   client.pem / client-key.pem     CN=it-client (mTLS clientcert auth domain), PKCS#8 key
#   other-ca.pem / other-ca-key.pem unrelated CA for "wrong CA" tests
set -eu
OUT=/certs
FILES="root-ca.pem root-ca-key.pem node.pem node-key.pem admin.pem admin-key.pem client.pem client-key.pem other-ca.pem other-ca-key.pem"

missing=0
for f in $FILES; do [ -s "$OUT/$f" ] || missing=1; done
if [ "$missing" = 0 ]; then
  echo "secure-certs: all files present in $OUT, skipping generation"
  exit 0
fi

mkdir -p "$OUT"
TMP=$(mktemp -d)
cd "$TMP"
DAYS=3650
SUBJ_BASE="/O=sdkts-it TEST ONLY"

# CA with key usage suitable for signing.
mkca() { # name cn
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$1-key.pem" 2>/dev/null
  openssl req -x509 -new -key "$1-key.pem" -sha256 -days "$DAYS" -subj "$SUBJ_BASE/CN=$2" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -out "$1.pem"
}

# Leaf signed by root-ca. name cn extfile-content
mkleaf() {
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$1-key.pem" 2>/dev/null
  openssl req -new -key "$1-key.pem" -subj "$SUBJ_BASE/CN=$2" -out "$1.csr"
  printf '%s\n' "$3" > "$1.ext"
  openssl x509 -req -in "$1.csr" -CA root-ca.pem -CAkey root-ca-key.pem -CAcreateserial \
    -sha256 -days "$DAYS" -extfile "$1.ext" -out "$1.pem" 2>/dev/null
}

mkca root-ca "sdkts-it test root CA"
mkca other-ca "sdkts-it unrelated test CA"

mkleaf node localhost "basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth,clientAuth
subjectAltName=DNS:localhost,IP:127.0.0.1,DNS:opensearch-secure"

mkleaf admin sdkts-it-admin "basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=clientAuth"

mkleaf client it-client "basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=clientAuth"

# genpkey already writes PKCS#8 ("BEGIN PRIVATE KEY"); verify so a toolchain change fails loudly.
for k in node-key.pem admin-key.pem client-key.pem; do
  grep -q 'BEGIN PRIVATE KEY' "$k" || { echo "secure-certs: $k is not PKCS#8" >&2; exit 1; }
done

for f in $FILES; do cp "$f" "$OUT/$f"; done
# World-readable so the opensearch user (uid 1000) and host-side tests can read them; the
# directory is world-writable so a non-root host user can delete files docker created as root.
chmod 0644 "$OUT"/*.pem
chmod 0777 "$OUT"
rm -rf "$TMP"
echo "secure-certs: generated TEST ONLY certificates in $OUT"
