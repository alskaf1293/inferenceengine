# Route-smoke PDN config.
#
# This intentionally avoids creating stdcell rails, stripes, rings, or macro
# grids. The N-block parent route smoke only checks signal stitching between
# frozen hard macros; full PDN is restored in fullsignoff mode.
source $::env(SCRIPTS_DIR)/openroad/common/set_global_connections.tcl
set_global_connections
