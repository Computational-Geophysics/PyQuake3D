"""Surface displacements and velocities in East, North, Up coordinates."""
from pathlib import Path
import os
import xml.etree.ElementTree as ET

import numpy as np


YEAR = 365.25 * 86400.


def fault_sources(triangles, basis):
    """Orient triangle normals and project the fault basis onto source strike/dip."""
    triangles = np.array(triangles, dtype=float, copy=True)
    basis = np.asarray(basis).reshape(-1, 3, 3)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    reverse = np.einsum('ij,ij->i', normal, basis[:, 2]) < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    normal[reverse] *= -1
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    strike = np.cross([0., 0., 1.], normal)
    length = np.linalg.norm(strike, axis=1)
    horizontal = length < 1e-12
    strike[~horizontal] /= length[~horizontal, None]
    strike[horizontal] = np.column_stack((normal[horizontal, 2], np.zeros((horizontal.sum(), 2))))
    source_basis = np.stack((strike, np.cross(normal, strike)), axis=1)
    projection = np.einsum('nac,nbc->nba', basis[:, :2], source_basis)
    return triangles, projection


class ElasticSurface:
    """Direct elastic dislocations on a regular two-dimensional receiver grid."""
    def __init__(self, triangles, basis, lambda_pa, mu_pa, half_space, spacing_m, padding_m):
        self.triangles, self.projection = fault_sources(triangles, basis)
        self.nu = lambda_pa / (2 * (lambda_pa + mu_pa))
        bounds = self.triangles.reshape(-1, 3)[:, :2]
        lower = bounds.min(axis=0) - padding_m
        span = bounds.max(axis=0) + padding_m - lower
        count = np.maximum(2, np.ceil(span / spacing_m).astype(int))
        # Cell-centred receivers avoid the aligned surface trace of a planar fault.
        self.east = lower[0] + (np.arange(count[0]) + 0.5) * spacing_m
        self.north = lower[1] + (np.arange(count[1]) + 0.5) * spacing_m
        x, y = np.meshgrid(self.east, self.north)
        self.coordinates = x.ravel(), y.ravel(), np.zeros(x.size)
        try:
            from greenfunctions_lib import dislocation_displacement as kernel
        except ImportError:
            from pyquake3d import DH_greenfunction as kernel
        self.evaluate = kernel.TDdispHS if half_space else kernel.TDdispFS

    def response(self, slip):
        slip_sd = np.einsum('nij,nj->ni', self.projection, slip)
        field = np.zeros(self.coordinates[0].shape + (3,))
        for index in np.flatnonzero(np.any(slip_sd, axis=1)):
            strike, dip = slip_sd[index]
            # The Python half-space kernel mirrors its vertex inputs in place.
            vertices = self.triangles[index].copy()
            field += np.stack(self.evaluate(*self.coordinates, *vertices, strike, dip, 0., self.nu), axis=-1)
        return field.reshape(len(self.north), len(self.east), 3)


class SurfaceSeries:
    """Write surface grids and a ParaView collection at accepted output steps."""
    def __init__(self, directory, east, north):
        import pyvista as pv

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.grid = pv.ImageData(dimensions=(len(east), len(north), 1),
                                 spacing=(east[1]-east[0], north[1]-north[0], 1.),
                                 origin=(east[0], north[0], 0.)).cast_to_unstructured_grid()
        self.records = {}

    def write(self, step, time, quantities):
        self.grid.point_data.clear()
        for quantity, (elastic, _) in quantities.items():
            unit = 'm' if quantity == 'displacement' else 'm_per_s'
            vector = elastic.reshape(-1, 3)
            prefix = f'total_{quantity}'
            self.grid.point_data[f'{prefix}_{unit}'] = vector
            for index, component in enumerate('XYZ'):
                self.grid.point_data[f'{prefix}_{component}_{unit}'] = vector[:, index]
        quantity = next(iter(quantities))
        unit = 'm' if quantity == 'displacement' else 'm_per_s'
        self.grid.set_active_vectors(f'total_{quantity}_{unit}')
        self.grid.field_data['Step'] = np.array([step], dtype=np.int64)
        self.grid.field_data['TimeSeconds'] = np.array([time])
        self.grid.field_data['TimeYears'] = np.array([time / YEAR])
        self.grid.field_data['TimeValue'] = np.array([time / YEAR])
        filename = f'step{step}.vtu'
        tmp = self.directory / f'step{step}.tmp.vtu'
        try:
            self.grid.save(tmp)
            os.replace(tmp, self.directory / filename)
        finally:
            tmp.unlink(missing_ok=True)

        records = self.records | {step: (time / YEAR, filename)}
        root = ET.Element('VTKFile', type='Collection', version='0.1', byte_order='LittleEndian')
        collection = ET.SubElement(root, 'Collection')
        for year, file in records.values():
            ET.SubElement(collection, 'DataSet', timestep=f'{year:.17g}', group='', part='0', file=file)
        tmp = self.directory / 'surface.pvd.tmp'
        try:
            ET.ElementTree(root).write(tmp, encoding='utf-8', xml_declaration=True)
            os.replace(tmp, self.directory / 'surface.pvd')
        finally:
            tmp.unlink(missing_ok=True)
        self.records = records
